from tensorflow.keras.layers import Input, Dense, Flatten, Dropout, MaxPooling1D, Conv1D, BatchNormalization,\
    Activation, Concatenate
from tensorflow.keras.optimizers import SGD, Adadelta, Adam, RMSprop
from tensorflow.keras.models import Model
from tensorflow.keras.metrics import BinaryAccuracy
from tensorflow.keras import backend


backend.set_floatx('float32')

MODEL_NAME = "chandra_sbsf"

_OPTIMIZER = [SGD(lr=0.01, nesterov=True),  # [0]
              Adadelta(lr=0.01),  # [1]
              Adam(lr=0.01),  # [2]
              RMSprop(lr=0.01)]  # [3]

filters = 2
kernel_size = 20
pool_size = 2
dropout_rate = 0.5


def create(k):

    input_shape = (501, 1)

    pre_merge_layers = []
    input_layers = []

    for i in range(k):

        input_layer = Input(shape=input_shape, name=f"input_{i}")
        input_layers.append(input_layer)

        conv_layer = Conv1D(filters=filters,
                            kernel_size=kernel_size,
                            use_bias=False,
                            name=f"conv_{i}")(input_layer)

        activation = Activation(activation='linear', name=f"activation_{i}")(conv_layer)
        batch = BatchNormalization(name=f"batch_norm_{i}")(activation)
        dropout = Dropout(rate=dropout_rate, name=f"dropout_{i}")(batch, training=False)
        pooling = MaxPooling1D(pool_size=pool_size, name=f"pooling_{i}")(dropout)
        flatten = Flatten(name=f"flatten_{i}")(pooling)

        pre_merge_layers.append(flatten)

    if k > 1:
        merge_layer = Concatenate()(pre_merge_layers)
    else:
        merge_layer = flatten
    
    output = Dense(1,
                   use_bias=False)(merge_layer)
    activation_out = Activation(activation='sigmoid')(output)

    # compile model with k networks
    model = Model(inputs=input_layers, outputs=[activation_out])
    model.compile(loss="binary_crossentropy",
                  optimizer=_OPTIMIZER[2],
                  metrics=[BinaryAccuracy(name="binary_accuracy", threshold=0.5)])

    print(">> model created.")
    return model
