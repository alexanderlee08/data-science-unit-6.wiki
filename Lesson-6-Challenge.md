To select a dataset that would be appropriate, I went to Kaggle to look at the difference challenges they had.  I found this one: https://www.kaggle.com/c/tgs-salt-identification-challenge/ which is to find salt deposits from black and white images that are 128 x 128.  They supply thousands of these images.

I took the algorithm from this kernel: https://www.kaggle.com/jesperdramsch/intro-to-seismic-salt-and-how-to-geophysics/comments

I modify it for the Challenge.

Since the code is in the link above, I do not see the point of reposting it.  

### 1: window size
The first modification was to change the size of the window from 3,3 to 5,5

```python
# Build U-Net model
inputs = Input((im_height, im_width, im_chan))
s = Lambda(lambda x: x / 255) (inputs)

c1 = Conv2D(8, (5, 5), activation='relu', padding='same') (s)
c1 = Conv2D(8, (5, 5), activation='relu', padding='same') (c1)
p1 = MaxPooling2D((2, 2)) (c1)

c2 = Conv2D(16, (5, 5), activation='relu', padding='same') (p1)
c2 = Conv2D(16, (5, 5), activation='relu', padding='same') (c2)
p2 = MaxPooling2D((2, 2)) (c2)

c3 = Conv2D(32, (5, 5), activation='relu', padding='same') (p2)
c3 = Conv2D(32, (5, 5), activation='relu', padding='same') (c3)
p3 = MaxPooling2D((2, 2)) (c3)

c4 = Conv2D(64, (5, 5), activation='relu', padding='same') (p3)
c4 = Conv2D(64, (5, 5), activation='relu', padding='same') (c4)
p4 = MaxPooling2D(pool_size=(2, 2)) (c4)

c5 = Conv2D(128, (5, 5), activation='relu', padding='same') (p4)
c5 = Conv2D(128, (5, 5), activation='relu', padding='same') (c5)

u6 = Conv2DTranspose(64, (2, 2), strides=(2, 2), padding='same') (c5)
u6 = concatenate([u6, c4])
c6 = Conv2D(64, (5, 5), activation='relu', padding='same') (u6)
c6 = Conv2D(64, (5, 5), activation='relu', padding='same') (c6)

u7 = Conv2DTranspose(32, (2, 2), strides=(2, 2), padding='same') (c6)
u7 = concatenate([u7, c3])
c7 = Conv2D(32, (5, 5), activation='relu', padding='same') (u7)
c7 = Conv2D(32, (5, 5), activation='relu', padding='same') (c7)

u8 = Conv2DTranspose(16, (2, 2), strides=(2, 2), padding='same') (c7)
u8 = concatenate([u8, c2])
c8 = Conv2D(16, (5, 5), activation='relu', padding='same') (u8)
c8 = Conv2D(16, (5, 5), activation='relu', padding='same') (c8)

u9 = Conv2DTranspose(8, (2, 2), strides=(2, 2), padding='same') (c8)
u9 = concatenate([u9, c1], axis=3)
c9 = Conv2D(8, (5, 5), activation='relu', padding='same') (u9)
c9 = Conv2D(8, (5, 5), activation='relu', padding='same') (c9)

outputs = Conv2D(1, (1, 1), activation='sigmoid') (c9)

model2 = Model(inputs=[inputs], outputs=[outputs])
model2.compile(optimizer='adam', loss='binary_crossentropy', metrics=[mean_iou])
model2.summary()
```

It ran through all 30 epochs and ended with: Epoch 00030: val_loss did not improve from 0.19509.

It took a long time for each epoch.

# 2 Adadelta

Next I changed the optimizer to 'Adadelta' since in the keras description it says Adadelta adopts its learning rate.

What happened was that the epoches were not so long, but it ended with about the same loss.

Epoch 00028: val_loss did not improve from 0.19598
Epoch 00028: early stopping

# 3 granularity of convolution windows.

Next I go back to the original settings although I cut out some layers so that the pattern searching doesn't happen with the same granularity (such as by a factor of 4 instead of the original 2).

```python
# Build U-Net model
inputs = Input((im_height, im_width, im_chan))
s = Lambda(lambda x: x / 255) (inputs)

c1 = Conv2D(8, (3, 3), activation='relu', padding='same') (s)
c1 = Conv2D(8, (3, 3), activation='relu', padding='same') (c1)
p1 = MaxPooling2D((2, 2)) (c1)

c3 = Conv2D(32, (3, 3), activation='relu', padding='same') (p1)
c3 = Conv2D(32, (3, 3), activation='relu', padding='same') (c3)
p3 = MaxPooling2D((2, 2)) (c3)

c5 = Conv2D(128, (3, 3), activation='relu', padding='same') (p3)
c5 = Conv2D(128, (3, 3), activation='relu', padding='same') (c5)

u7 = Conv2DTranspose(32, (2, 2), strides=(2, 2), padding='same') (c5)
u7 = concatenate([u7, c3])
c7 = Conv2D(32, (3, 3), activation='relu', padding='same') (u7)
c7 = Conv2D(32, (3, 3), activation='relu', padding='same') (c7)

u9 = Conv2DTranspose(8, (2, 2), strides=(2, 2), padding='same') (c7)
u9 = concatenate([u9, c1], axis=3)
c9 = Conv2D(8, (3, 3), activation='relu', padding='same') (u9)
c9 = Conv2D(8, (3, 3), activation='relu', padding='same') (c9)

outputs = Conv2D(1, (1, 1), activation='sigmoid') (c9)

model4 = Model(inputs=[inputs], outputs=[outputs])
model4.compile(optimizer='adam', loss='binary_crossentropy', metrics=[mean_iou])
model4.summary()
```

With this, I get more loss

Epoch 00030: val_loss did not improve from 0.21285

## 5 Softmax

Despite that this wasn't really a classification problem, which is how softmax can be used for k categories, I tried it as the activation.  Now the algorithm had no improvement from the first run.

Epoch 00006: val_loss did not improve from 11.93819
Epoch 00006: early stopping

## 6 Adadelta with 5,5

Now I tried a combination of Adadelta with a window of 5,5.

```python
# Build U-Net model
inputs = Input((im_height, im_width, im_chan))
s = Lambda(lambda x: x / 255) (inputs)

c1 = Conv2D(8, (5, 5), activation='relu', padding='same') (s)
c1 = Conv2D(8, (5, 5), activation='relu', padding='same') (c1)
p1 = MaxPooling2D((2, 2)) (c1)

c2 = Conv2D(16, (5, 5), activation='relu', padding='same') (p1)
c2 = Conv2D(16, (5, 5), activation='relu', padding='same') (c2)
p2 = MaxPooling2D((2, 2)) (c2)

c3 = Conv2D(32, (5, 5), activation='relu', padding='same') (p2)
c3 = Conv2D(32, (5, 5), activation='relu', padding='same') (c3)
p3 = MaxPooling2D((2, 2)) (c3)

c4 = Conv2D(64, (5, 5), activation='relu', padding='same') (p3)
c4 = Conv2D(64, (5, 5), activation='relu', padding='same') (c4)
p4 = MaxPooling2D(pool_size=(2, 2)) (c4)

c5 = Conv2D(128, (5, 5), activation='relu', padding='same') (p4)
c5 = Conv2D(128, (5, 5), activation='relu', padding='same') (c5)

u6 = Conv2DTranspose(64, (2, 2), strides=(2, 2), padding='same') (c5)
u6 = concatenate([u6, c4])
c6 = Conv2D(64, (5, 5), activation='relu', padding='same') (u6)
c6 = Conv2D(64, (5, 5), activation='relu', padding='same') (c6)

u7 = Conv2DTranspose(32, (2, 2), strides=(2, 2), padding='same') (c6)
u7 = concatenate([u7, c3])
c7 = Conv2D(32, (5, 5), activation='relu', padding='same') (u7)
c7 = Conv2D(32, (5, 5), activation='relu', padding='same') (c7)

u8 = Conv2DTranspose(16, (2, 2), strides=(2, 2), padding='same') (c7)
u8 = concatenate([u8, c2])
c8 = Conv2D(16, (5, 5), activation='relu', padding='same') (u8)
c8 = Conv2D(16, (5, 5), activation='relu', padding='same') (c8)

u9 = Conv2DTranspose(8, (2, 2), strides=(2, 2), padding='same') (c8)
u9 = concatenate([u9, c1], axis=3)
c9 = Conv2D(8, (5, 5), activation='relu', padding='same') (u9)
c9 = Conv2D(8, (5, 5), activation='relu', padding='same') (c9)

outputs = Conv2D(1, (1, 1), activation='sigmoid') (c9)

model6 = Model(inputs=[inputs], outputs=[outputs])
model6.compile(optimizer='Adadelta', loss='binary_crossentropy', metrics=[mean_iou])
model6.summary()
```

Interestingly, loss did not really improve beyond what the other algorithms did, but it required less epoches to get there.

It did run long.

Epoch 00019: val_loss did not improve from 0.19089
Epoch 00019: early stopping

## 6 Adadelta, 5,5 and a factor of 4 instead of 2 for the layers.

Since Adadelta with a window of 5,5 found the optimization point faster (less epoches) than the other settings with more accuracy, I decided to see if it could still improve further with less layers.  I am not sure if this many layers are thorough or if it is overfitting.

```python
# Build U-Net model
inputs = Input((im_height, im_width, im_chan))
s = Lambda(lambda x: x / 255) (inputs)

c1 = Conv2D(8, (5, 5), activation='relu', padding='same') (s)
c1 = Conv2D(8, (5, 5), activation='relu', padding='same') (c1)
p1 = MaxPooling2D((2, 2)) (c1)

c3 = Conv2D(32, (5, 5), activation='relu', padding='same') (p1)
c3 = Conv2D(32, (5, 5), activation='relu', padding='same') (c3)
p3 = MaxPooling2D((2, 2)) (c3)

c5 = Conv2D(128, (5, 5), activation='relu', padding='same') (p3)
c5 = Conv2D(128, (5, 5), activation='relu', padding='same') (c5)

u7 = Conv2DTranspose(32, (2, 2), strides=(2, 2), padding='same') (c5)
u7 = concatenate([u7, c3])
c7 = Conv2D(32, (5, 5), activation='relu', padding='same') (u7)
c7 = Conv2D(32, (5, 5), activation='relu', padding='same') (c7)

u9 = Conv2DTranspose(8, (2, 2), strides=(2, 2), padding='same') (c7)
u9 = concatenate([u9, c1], axis=3)
c9 = Conv2D(8, (5, 5), activation='relu', padding='same') (u9)
c9 = Conv2D(8, (5, 5), activation='relu', padding='same') (c9)

outputs = Conv2D(1, (1, 1), activation='sigmoid') (c9)

model7 = Model(inputs=[inputs], outputs=[outputs])
model7.compile(optimizer='Adadelta', loss='binary_crossentropy', metrics=[mean_iou])
model7.summary()
```

It did not make much of an improvement but seemed to be missing some information at a factor of 4.

Epoch 00028: val_loss did not improve from 0.20376
Epoch 00028: early stopping

# Conclusion

The best model was #6 Adadelta with 5,5 which ran faster (needed less epoches to stablize) and was more accurate, so that seemed to offer the best of all worlds.  It would be interesting to see if including a layer with a filter of 4 would overfit too much.