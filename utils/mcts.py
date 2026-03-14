import numpy as np
import torch
import math
from collections import defaultdict
from typing import Dict, List, Tuple, Optional, Callable
from models.efficientzero_net import EfficientZeroNet, support_to_scalar


class MinMaxStats:
    """Tracks running min/max of backed-up Q-values for UCB normalization."""

    def __init__(self):
        self.min = float("inf")
        self.max = float("-inf")

    def update(self, value: float):
        self.min = min(self.min, value)
        self.max = max(self.max, value)

    def normalize(self, value: float) -> float:
        if self.max > self.min:
            return (value - self.min) / (self.max - self.min)
        return value


class Node:
    def __init__(
        self,
        prior: float = 0.0,
        legal_actions: Optional[List[int]] = None,
        state: Optional[object] = None,
    ):
        self.prior = prior
        self.visit_count = 0
        self.value_sum = 0.0
        self.children: Dict[int, "Node"] = {}
        self.hidden_state: Optional[torch.Tensor] = None
        self.reward = 0.0
        # Transformer reward context: (seq_len, hidden_size) without batch dim
        self.reward_context: Optional[torch.Tensor] = None
        self.legal_actions: List[int] = legal_actions or []
        self.state: Optional[object] = state

    def expanded(self) -> bool:
        return len(self.children) > 0

    def value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count


class MCTS:
    def __init__(self, network: EfficientZeroNet, config):
        self.network = network
        self.config = config
        self.action_size = config.action_size
        self.c_base = config.c_base
        self.c_init = config.c_init
        self.dirichlet_alpha = config.dirichlet_alpha
        self.dirichlet_epsilon = config.dirichlet_epsilon
        self.temperature = config.temperature
        self.discount = config.discount

        self.network.eval()

    def run(
        self,
        root_observation: np.ndarray,
        legal_actions: List[int],
        *,
        root_state: Optional[object] = None,
        transition_fn: Optional[Callable[[object, int], object]] = None,
        legal_actions_fn: Optional[Callable[[object], List[int]]] = None,
    ) -> Tuple[Dict[int, int], Dict[int, float], float]:
        """Run MCTS simulations and return (visit_counts, action_probs, root_value)."""
        min_max_stats = MinMaxStats()

        root = self._create_root_node(root_observation, legal_actions, root_state)
        self._add_dirichlet_noise(root)

        num_simulations = self.config.num_simulations
        batch_size = 8
        sims_done = 0

        use_state = (
            root_state is not None
            and transition_fn is not None
            and legal_actions_fn is not None
        )

        while sims_done < num_simulations:
            current_batch = min(batch_size, num_simulations - sims_done)

            # SELECT: gather leaves, applying virtual losses after each selection
            leaves = []
            for _ in range(current_batch):
                path, leaf, parent, action = self._select_leaf(root, min_max_stats)
                self._add_virtual_loss(path)
                leaves.append((path, leaf, parent, action))

            # EXPAND + BACKPROPAGATE

            # Pass 1: collect unexpanded leaves, deduplicate same-node duplicates
            expanded_indices = set()
            to_expand = []  # (i, path, leaf, parent, action)
            for i, (path, leaf, parent, action) in enumerate(leaves):
                if not leaf.expanded() and parent is not None and i not in expanded_indices:
                    expanded_indices.add(i)
                    to_expand.append((i, path, leaf, parent, action))
                    for j in range(i + 1, len(leaves)):
                        if leaves[j][1] is leaf:
                            expanded_indices.add(j)

            # Pass 2: group by reward_context seq_len, one batched call per group
            groups = defaultdict(list)
            for item in to_expand:
                seq_len = item[3].reward_context.shape[0]
                groups[seq_len].append(item)

            results = {}  # i -> (next_hidden, reward_logits, policy_logits, value_logits, next_reward_ctx)
            for seq_len, group in groups.items():
                hiddens = torch.stack([p.hidden_state for _, _, _, p, _ in group])
                acts = torch.tensor([a for _, _, _, _, a in group], dtype=torch.long)
                ctxs = torch.stack([p.reward_context for _, _, _, p, _ in group])
                with torch.no_grad():
                    nh, rl, pl, vl, nrc = self.network.recurrent_inference(hiddens, acts, ctxs)
                for k, (i, _, _, _, _) in enumerate(group):
                    results[i] = (nh[k], rl[k:k+1], pl[k:k+1], vl[k:k+1], nrc[k])

            # Pass 3: distribute results, expand each leaf, backpropagate
            for i, path, leaf, parent, action in to_expand:
                next_hidden, reward_logits, policy_logits, value_logits, next_reward_ctx = results[i]

                reward = support_to_scalar(
                    reward_logits, self.config.value_support_size
                ).item()
                value = support_to_scalar(
                    value_logits, self.config.value_support_size
                ).item()

                leaf.hidden_state = next_hidden.detach()
                leaf.reward = reward
                leaf.reward_context = next_reward_ctx.detach()

                if use_state and parent.state is not None:
                    next_state = transition_fn(parent.state, action)
                    leaf.state = next_state
                    leaf_actions = legal_actions_fn(next_state)
                else:
                    leaf_actions = parent.legal_actions
                leaf.legal_actions = list(leaf_actions)

                priors = self._policy_priors(policy_logits, leaf.legal_actions)
                for i, a in enumerate(leaf.legal_actions):
                    leaf.children[a] = Node(prior=float(priors[i]))

                self._remove_virtual_loss(path)
                self._backpropagate(path, value, min_max_stats)

            # Already-expanded leaves: backpropagate their current value
            for i, (path, leaf, parent, action) in enumerate(leaves):
                if i not in expanded_indices:
                    self._remove_virtual_loss(path)
                    self._backpropagate(path, leaf.value(), min_max_stats)

            sims_done += current_batch

        visit_counts = self._get_visit_counts(root)
        action_probs = self._get_action_probs(root)
        return visit_counts, action_probs, root.value()

    def _create_root_node(
        self,
        observation: np.ndarray,
        legal_actions: List[int],
        root_state: Optional[object] = None,
    ) -> Node:
        root = Node(prior=0.0, legal_actions=legal_actions, state=root_state)

        with torch.no_grad():
            obs_tensor = torch.from_numpy(observation).float().unsqueeze(0)
            hidden, reward_logits, policy_logits, value_logits, reward_context = (
                self.network.initial_inference(obs_tensor)
            )

        value = support_to_scalar(value_logits, self.config.value_support_size).item()
        root.hidden_state = hidden.squeeze(0).detach()
        root.reward_context = reward_context.squeeze(0).detach()  # (1, hidden_size)

        priors = self._policy_priors(policy_logits, legal_actions)
        for i, a in enumerate(legal_actions):
            root.children[a] = Node(prior=float(priors[i]))

        root.visit_count += 1
        root.value_sum += value

        return root

    def _select_leaf(
        self,
        root: Node,
        min_max_stats: MinMaxStats,
    ) -> Tuple[List[Tuple["Node", int, "Node"]], "Node", Optional["Node"], Optional[int]]:
        """Walk tree via UCB until reaching an unexpanded leaf."""
        node = root
        path: List[Tuple[Node, int, Node]] = []
        parent: Optional[Node] = None
        last_action: Optional[int] = None

        while node.expanded():
            action = self._ucb_select(node, min_max_stats)
            child = node.children[action]
            path.append((node, action, child))
            parent = node
            last_action = action
            node = child

        return path, node, parent, last_action

    def _ucb_select(
        self, node: Node, min_max_stats: MinMaxStats
    ) -> int:
        """MuZero UCB formula with Q-value normalization via MinMaxStats."""
        parent_visit = node.visit_count
        c = math.log((1 + parent_visit + self.c_base) / self.c_base) + self.c_init

        best_score = -float("inf")
        best_action = node.legal_actions[0]

        for a in node.legal_actions:
            child = node.children[a]
            q = min_max_stats.normalize(child.value())
            n_a = child.visit_count
            ucb = q + c * child.prior * math.sqrt(parent_visit) / (1 + n_a)
            if ucb > best_score:
                best_score = ucb
                best_action = a

        return best_action

    def _add_virtual_loss(self, path: List[Tuple["Node", int, "Node"]]):
        """Temporarily penalize path nodes to discourage re-selection in the same batch."""
        for node, action, child in path:
            child.visit_count += 1
            child.value_sum -= 1.0

    def _remove_virtual_loss(self, path: List[Tuple["Node", int, "Node"]]):
        """Undo virtual losses before real backpropagation."""
        for node, action, child in path:
            child.visit_count -= 1
            child.value_sum += 1.0

    def _backpropagate(
        self,
        path: List[Tuple["Node", int, "Node"]],
        value: float,
        min_max_stats: MinMaxStats,
    ):
        """Walk path in reverse, updating visit counts and value estimates."""
        for node, action, child in reversed(path):
            child.visit_count += 1
            child.value_sum += value
            min_max_stats.update(child.value())
            value = child.reward + self.discount * value

        if path:
            root_node = path[0][0]
            root_node.visit_count += 1
            root_node.value_sum += value
            min_max_stats.update(root_node.value())

    def _add_dirichlet_noise(self, root: Node):
        noise = np.random.dirichlet([self.dirichlet_alpha] * len(root.legal_actions))
        for i, a in enumerate(root.legal_actions):
            child = root.children[a]
            child.prior = (
                (1 - self.dirichlet_epsilon) * child.prior
                + self.dirichlet_epsilon * noise[i]
            )

    def _get_visit_counts(self, root: Node) -> Dict[int, int]:
        return {a: root.children[a].visit_count for a in root.legal_actions}

    def _get_action_probs(
        self, root: Node
    ) -> Dict[int, float]:
        visit_counts = np.array(
            [root.children[a].visit_count for a in root.legal_actions], dtype=np.float32
        )

        if self.temperature == 0:
            probs = np.zeros_like(visit_counts)
            probs[np.argmax(visit_counts)] = 1.0
        else:
            visit_counts = np.power(visit_counts + 1e-10, 1.0 / self.temperature)
            probs = visit_counts / visit_counts.sum()

        return {a: float(probs[i]) for i, a in enumerate(root.legal_actions)}

    def _policy_priors(
        self, policy_logits: torch.Tensor, legal_actions: List[int]
    ) -> np.ndarray:
        """Compute priors over legal actions only (masked softmax)."""
        if policy_logits.dim() == 2:
            policy_logits = policy_logits.squeeze(0)
        logits = policy_logits.detach().cpu().numpy()
        legal_logits = logits[legal_actions]
        exp_logits = np.exp(legal_logits - np.max(legal_logits))
        return exp_logits / exp_logits.sum()

    def _softmax(self, x: np.ndarray) -> np.ndarray:
        exp_x = np.exp(x - np.max(x))
        return exp_x / exp_x.sum()

    def get_best_action(
        self,
        root_observation: np.ndarray,
        legal_actions: List[int],
        temperature: Optional[float] = None,
        **kwargs,
    ) -> int:
        visit_counts, action_probs, root_value = self.run(
            root_observation, legal_actions, **kwargs
        )

        temp = temperature if temperature is not None else self.temperature

        if temp == 0:
            return max(visit_counts.items(), key=lambda x: x[1])[0]

        actions = list(action_probs.keys())
        probs = list(action_probs.values())
        return int(np.random.choice(actions, p=probs))
