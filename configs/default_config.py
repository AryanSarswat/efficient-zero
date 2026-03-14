class Config:
    # Environment
    observation_size = 8 * 8 * 12  # Example for chess (8x8 board, 12 channels)
    action_size = 4672  # Example: chess has many possible moves; this is a placeholder

    # Network
    hidden_size = 512
    lstm_hidden_size = 512  # Used as dim_feedforward base for reward transformer

    # Training
    lr = 0.001
    batch_size = 32
    buffer_size = 100000
    num_simulations = 50  # Number of MCTS simulations per move
    td_steps = 5  # TD steps for return estimation
    num_unroll_steps = 5  # Number of steps to unroll the dynamics network
    td_lambda = 0.9  # Lambda for TD-lambda return
    discount = 0.997
    max_moves = 512  # Maximum moves per game

    # MCTS
    c_base = 19652  # MuZero paper UCB base constant
    c_init = 1.25   # MuZero paper UCB init constant
    dirichlet_alpha = 0.3  # Dirichlet noise parameter
    dirichlet_epsilon = 0.25  # Dirichlet noise weight at root
    temperature = 1.0  # Temperature for visit count softmax

    # Consistency loss
    projection_size = 256
    prediction_head_size = 256
    consistency_coeff = 2.0

    # Loss weights
    policy_loss_coeff = 1.0
    value_loss_coeff = 0.25
    reward_loss_coeff = 1.0

    # Categorical value/reward support (range [-support_size, support_size])
    value_support_size = 300  # 601 bins total

    # Transformer reward predictor
    reward_transformer_heads = 4
    reward_transformer_layers = 1

    # Prioritized replay
    priority_alpha = 0.6
    priority_beta = 0.4

    # Training schedule
    weight_decay = 1e-4
    max_grad_norm = 5.0
    training_steps = 100000
    min_buffer_size = 128
    max_episodes = 1000
    target_net_update_freq = 100
    lr_warmup_steps = 1000
