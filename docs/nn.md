## Module

::: stackgrad.module.Module
::: stackgrad.module.Sequential

## Neural Network classes

::: stackgrad.layers.Linear
::: stackgrad.conv.Conv2d
::: stackgrad.conv.ConvTranspose2d
::: stackgrad.conv.MaxPool2d
::: stackgrad.conv.AvgPool2d
::: stackgrad.conv.Upsample
::: stackgrad.conv.Flatten
::: stackgrad.layers.Embedding
::: stackgrad.layers.LayerNorm
::: stackgrad.layers.RMSNorm
::: stackgrad.layers.GroupNorm
::: stackgrad.layers.BatchNorm1d
::: stackgrad.layers.BatchNorm2d
::: stackgrad.layers.Dropout
::: stackgrad.layers.SwiGLU
::: stackgrad.moe.MoE
::: stackgrad.rnn.RNN
::: stackgrad.rnn.LSTM
::: stackgrad.rnn.GRU
::: stackgrad.attention.Attention
::: stackgrad.attention.KVCache
::: stackgrad.gpt.TransformerLM

## Activations

::: stackgrad.layers.ReLU
::: stackgrad.layers.Sigmoid
::: stackgrad.layers.Tanh
::: stackgrad.layers.GELU
::: stackgrad.layers.Softmax

## Functional

::: stackgrad.functional
    options:
        show_root_heading: false
        show_source: false

## Loss Functions

::: stackgrad.loss
    options:
        show_root_heading: false
        show_source: false

## Optimizers

::: stackgrad.optim.SGD
::: stackgrad.optim.Adam
::: stackgrad.optim.AdamW
::: stackgrad.optim.cosine_lr
::: stackgrad.optim.cosine_restarts_lr
::: stackgrad.optim.clip_grad_norm
::: stackgrad.optim.LossScaler

## Load/Save

::: stackgrad.state.load_safetensors
::: stackgrad.state.iter_safetensors
::: stackgrad.state.save_training
::: stackgrad.state.load_training

`Module.save`, `Module.load`, `Module.state_dict`, and `Module.load_state_dict` are listed under [Module](#stackgrad.module.Module).

## Data

::: stackgrad.data.DataLoader

## Gradient checking

::: stackgrad.grad_check.numerical_gradient
::: stackgrad.grad_check.check_gradient
