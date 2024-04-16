from tensorflow.keras.layers import Input, Dense, Flatten, Dropout, MaxPooling1D, Conv1D, BatchNormalization,\
    Activation
from tensorflow.keras.optimizers import SGD, Adadelta, Adam, RMSprop
from tensorflow.keras import activations
from tensorflow.keras.models import Model
from tensorflow.keras.metrics import BinaryAccuracy
from tensorflow.keras import Sequential
from tensorflow.keras import backend

backend.set_floatx('float32')

MODEL_NAME = "chandra_basic"

_OPTIMIZER = [SGD(lr=0.01, nesterov=True),  # [0]
              Adadelta(lr=0.01),  # [1]
              Adam(lr=0.01),  # [2]
              RMSprop(lr=0.01)]  # [3]

filters = 2
kernel_size = 20
pool_size = 2
dropout_rate = 0.5


def create(k=2):

    input_shape = (501, k)

    input_layer = Input(shape=input_shape)
    conv1d = Conv1D(filters=filters,
                    kernel_size=kernel_size,
                    use_bias=False)(input_layer)
    activation1 = Activation(activation='linear')(conv1d)
    batch1 = BatchNormalization()(activation1)
    dropout = Dropout(rate=dropout_rate)(batch1, training=False)  # set True to activate Dropout-Layer for validation
    pooling = MaxPooling1D(pool_size=pool_size)(dropout)
    flatten = Flatten()(pooling)
    output = Dense(1,
                   use_bias=False)(flatten)
    activation2 = Activation(activation='sigmoid')(output)
    model = Model(inputs=[input_layer], outputs=[activation2])
    model.compile(loss="binary_crossentropy",
                  optimizer=_OPTIMIZER[2],
                  metrics=[BinaryAccuracy(name="binary_accuracy", threshold=0.5)])

    return model



