
from keras.layers import *
from keras.models import *
from keras.utils import *
import numpy as np
from tensorflow.keras.optimizers import Adam
from keras.layers import GlobalAveragePooling2D, Reshape, Dense, multiply

sq1x1 = "squeeze1x1"
exp1x1 = "expand1x1"
exp3x3 = "expand3x3"
relu = "relu_"

def squeeze_excite_block_2d(input_tensor, ratio=16):
    init = input_tensor
    channel_axis = -1
    filters = init.shape[channel_axis]
    se_shape = (1, 1, filters)

    se = GlobalAveragePooling2D()(init)
    se = Reshape(se_shape)(se)
    se = Dense(filters // ratio, activation='relu', kernel_initializer='he_normal', use_bias=False)(se)
    se = Dense(filters, activation='sigmoid', kernel_initializer='he_normal', use_bias=False)(se)

    x = multiply([init, se])
    return x

def fire_module_2d(x, fire_id, squeeze=16, expand=64):
    s_id = 'fire' + str(fire_id) + '/'
    x = Conv2D(squeeze, kernel_size=(1,1), padding='same', name=s_id + sq1x1)(x)
    x = Activation('relu', name=s_id + relu + sq1x1)(x)

    left = Conv2D(expand, kernel_size=(1,1), padding='same', name=s_id + exp1x1)(x)
    left = Activation('relu', name=s_id + relu + exp1x1)(left)

    right = Conv2D(expand, kernel_size=(3,3), padding='same', name=s_id + exp3x3)(x)
    right = Activation('relu', name=s_id + relu + exp3x3)(right)

    x = concatenate([left, right])
    return x

def inception_module_2d(x,
                     filters_1x1,
                     filters_3x3_reduce,
                     filters_3x3,
                     filters_5x5_reduce,
                     filters_5x5,
                     filters_pool_proj,
                     name=None):
    
    conv_1x1 = Conv2D(filters_1x1, kernel_size=(1,1), padding='same', activation='relu')(x)
    
    conv_3x3 = Conv2D(filters_3x3_reduce, kernel_size=(1,1), padding='same', activation='relu')(x)
    conv_3x3 = Conv2D(filters_3x3, kernel_size=(3,3), padding='same', activation='relu')(conv_3x3)

    conv_5x5 = Conv2D(filters_5x5_reduce, kernel_size=(1,1), padding='same', activation='relu')(x)
    conv_5x5 = Conv2D(filters_5x5, kernel_size=(5,5), padding='same', activation='relu')(conv_5x5)

    pool_proj = MaxPool2D((3,3), strides=(1,1), padding='same')(x)
    pool_proj = Conv2D(filters_pool_proj, kernel_size=(1,1), padding='same', activation='relu')(pool_proj)

    output = concatenate([conv_1x1, conv_3x3, conv_5x5, pool_proj])
    
    return output

def InceptionFireBlock_2d(input_tensor,squeeze=16, expand=32,name=0):
  x_pool = Conv2D(expand, kernel_size=(3,3), strides=(2,2), padding='same',activation='relu')(input_tensor)
  x_pool = BatchNormalization()(x_pool)

  inc = inception_module_2d(x_pool,
                     filters_1x1=squeeze,
                     filters_3x3_reduce=squeeze,
                     filters_3x3=expand,
                     filters_5x5_reduce=squeeze,
                     filters_5x5=expand,
                     filters_pool_proj=squeeze,
                     name="inception"+str(name))
  
  inc_con = Concatenate()([x_pool, inc])

  inc_con = squeeze_excite_block_2d(inc_con)

  se = fire_module_2d(inc_con, fire_id=name, squeeze=squeeze, expand=expand)
  x = Concatenate()([x_pool,inc,se])
  return x

def InceptionFireModule2D(input_shape, nb_class, depth=3):
  xin = Input(shape=input_shape)
  
  x = Conv2D(16, kernel_size=(3,3), strides=(1,1), padding='same', activation='relu')(xin)
  x = BatchNormalization()(x)

  x = Conv2D(16, kernel_size=(3,3), strides=(1,1), padding='same', activation='relu')(x)
  x = BatchNormalization()(x)
  Nf=16
  for w in range(0,3):
    x = InceptionFireBlock_2d(input_tensor=x, squeeze=(Nf*np.power(2,w))//2,expand=Nf*np.power(2,w),name=w)
  x = GlobalAveragePooling2D()(x)
  dense_256 = Dense(256, activation='relu',name='dense_256')(x)
  dense_128 = Dense(128, activation='relu',name='dense_128')(x)
  dense_64 = Dense(64, activation='relu',name='dense_64')(dense_128)

  x = Dense(nb_class, activation='softmax')(dense_64)
  model = Model(xin, x)

  model.compile(loss='binary_crossentropy', optimizer=Adam(lr=1e-3), metrics=['accuracy'])
  return model
