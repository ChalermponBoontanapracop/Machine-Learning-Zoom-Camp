
# Neural Networks and Deep Learning Notes

## Convolutional Neural Networks

A convolutional neural network (CNN) is a neural network commonly used for images. It receives an image as an array of pixel values and gradually transforms those numbers into information it can use to make predictions.

The model's work has two stages. The first is **feature extraction**, which identifies patterns in an image and where they occur. The second is **image classification**, which uses those patterns to predict the category of the image.

### 1. Filters read one region at a time

A **convolutional layer** uses several **filters**, each with its own set of weights. At each position in the image, the model multiplies the filter weights by the corresponding input values and adds the products together. This produces a single response value for that position.

The model then moves the filter to the next region and repeats the calculation with the same weights. This **weight sharing** allows a filter to detect the same pattern across the image. Collecting the responses from all positions produces a **feature map**, which records both the response values and where those responses occur.

One filter produces one feature map. A layer with several filters therefore produces several feature maps, each showing how its filter responds to different regions. The filter weights are **parameters** that the model adjusts during training to improve its predictions.

- **Kernel size** determines the height and width of the region a filter reads at each position.
- **Stride** determines how far the filter moves at each step. A larger stride produces fewer positions to calculate.
- **Padding** adds values around the input boundary so the filter can cover regions near the edges as intended and helps control the output size.

### 2. Stacking layers reveals more complex patterns

The first layer reads pixel values directly. Later layers read the feature maps produced by the preceding layer. When these maps are stacked, each becomes one **channel** of the next layer's input. A filter in that layer can therefore examine values from several channels in the same region.

Deeper layers build on earlier calculations. Early layers tend to detect **low-level features**, while later layers learn how those features occur together and detect more complex **high-level features**.

### 3. ReLU adjusts values and pooling reduces map size

**ReLU**, or Rectified Linear Unit, is an activation function applied to each value individually. It changes negative values to zero and leaves zero and positive values unchanged. Its formula is `f(x) = max(0, x)`.

ReLU introduces **nonlinearity** because it treats negative and positive values differently. Placing ReLU between convolutional layers allows the network to learn more complex relationships than repeated multiplication and addition alone.

**Pooling** reduces the height and width of a feature map by summarizing several values in a region as one value. **Max pooling** retains the highest value in each region. The next layer receives smaller maps that retain the strongest response in each region, while some detail about the response's exact location is reduced.

### 4. Organizing features into a vector

After feature extraction, the data still consists of maps across several channels. One way to prepare it for prediction is **flattening**, which arranges the values from all positions and channels into a single one-dimensional vector.

Flattening changes the arrangement of the data while preserving its values. The resulting feature vector collects the extracted information in a form that a dense layer can process.

### 5. Dense layers use features to make predictions

In a **dense layer**, also called a **fully connected layer**, each output receives information from every value in the input vector, using its own set of weights. The same feature can therefore contribute differently to different class scores.

For each output, the model multiplies every feature value by its corresponding weight, adds the results, and adds a **bias** that shifts the score up or down. Combining the weight sets for all outputs gives a **weight matrix**, allowing all scores to be calculated together.

The raw scores from the final layer are called **logits**. The next step depends on the classification task.

- **Binary classification** uses sigmoid to convert one score into the probability of the designated class. A threshold determines which class to predict.
- **Single-label multiclass classification** produces one score per class. Softmax converts all scores together into probabilities that sum to 1, and the class with the highest probability is selected.

## Transfer Learning

Convolutional layers extract image features, and dense layers use those features to calculate class scores. In this lesson, we reuse the feature extractor of a pretrained model for clothing classification and train a new prediction layer.

### 1. Reusing knowledge for a new task

**Transfer learning** uses a pretrained model as the starting point for a new task. Here, we use **Xception**, trained on **ImageNet**, a dataset with 1,000 classes.

During ImageNet training, the convolutional filters learned to detect image patterns. These features can be useful for other classification tasks. However, the original prediction component was trained for ImageNet's 1,000 classes, while our task has 10 clothing categories.

We divide the model into two components.

- The **base model** contains Xception's feature extraction layers and their pretrained weights.
- The new **classification head** receives the extracted features and learns how to use them to distinguish the 10 clothing categories.

### 2. Preparing images and labels

The data reader uses folder names as image labels. Before passing images to the model, we resize them consistently and apply Xception's `preprocess_input` function to prepare pixel values in the format the model expects. Initial experiments use 150 × 150 images to train faster.

Images are processed in **batches** of up to 32 images. Each image has three color channels, so a full batch has shape `(32, 150, 150, 3)`. The dimensions represent the number of images, height, width, and number of channels.

Labels use **one-hot encoding**. Each image has a vector with 10 positions. The position corresponding to its true class contains `1`, and the remaining positions contain `0`. Each image therefore has one true class.

The **training set** is used to update model weights. The **validation set** measures performance on images that do not update those weights. Both sets use the same image preparation, and the validation images are read in a fixed order in this lesson.

### 3. Connecting the base model to the classification head

Load the pretrained feature extractor with `weights='imagenet'` and remove the original ImageNet classification component with `include_top=False`.

**Freeze the base model** with `trainable=False` so training updates only the new classification head. Calling the base model with `training=False` makes layers such as Batch Normalization operate in inference mode, using statistics saved during previous training.

For one image in this setup, Xception produces an output of shape `5 × 5 × 2048`, or 2,048 feature maps of size `5 × 5`. **Global Average Pooling** averages all spatial positions within each channel, producing one value per channel. The result is a feature vector containing 2,048 values that summarize each channel's average response across its map.

Finally, `Dense(10)` receives the feature vector and produces 10 logits, one per class. Training adjusts this layer's weights so the extracted features can distinguish the clothing categories.

### 4. Defining the optimizer and loss

A **loss function** measures how well the model's scores agree with the true labels. For single-label multiclass classification with one-hot labels, this lesson uses **categorical cross-entropy**. Assigning a low probability to the true class produces a higher loss.

Because `Dense(10)` produces logits directly, `from_logits=True` tells the loss function to calculate the loss from those raw scores. To display class probabilities, apply softmax to the 10 scores.

The **optimizer** uses gradients, which describe how changing weights affects the loss, to adjust weights toward a lower loss. This lesson uses **Adam**. Its **learning rate** controls the size of the updates. Updates that are too large can make training fluctuate, while very small updates can slow learning.

Before training, `compile` specifies the optimizer, loss, and metrics to track. We monitor **accuracy**, the proportion of images whose predicted class is correct.

### 5. Training and reading the results

Calling `model.fit()` trains the model one batch at a time. One complete pass through the training set is an **epoch**. At the end of each epoch, the model is also evaluated on the validation set. Loss and accuracy values are saved in `history.history` to track progress.

In this experiment, training accuracy approaches 100%, while validation accuracy fluctuates around 80%. Training performance continues to improve, but validation performance levels off. This gap suggests **overfitting**, because additional learning from the training images provides little improvement on the held-out images.

## Adjusting the Learning Rate

The initial transfer learning model achieved about 80% validation accuracy with a learning rate of `0.01`. This lesson tests other values to see how quickly the model learns and which value gives the best performance on held-out images.

### 1. What the learning rate controls

The **learning rate** is a **hyperparameter**, a setting chosen before training. It controls the size of weight updates at each training step.

After processing a batch, the model calculates gradients indicating how to change weights to reduce the loss. The optimizer uses these gradients together with the learning rate to determine the updates.

- A rate that is **too low** changes weights only slightly. The model may not learn enough within the allotted epochs.
- A rate that is **too high** may cause large updates that overshoot regions of lower loss, making training unstable or ineffective.
- A rate suited to the experiment allows useful progress within the allotted epochs and good performance on validation images.

### 2. Changing one setting at a time

The lesson uses `make_model(learning_rate)` to create a fresh model for each value. The architecture stays the same, Xception remains frozen, and only the new prediction component is trained. Every experiment uses the same data, Adam optimizer, and 10 epochs. The learning rates tested are `0.0001`, `0.001`, `0.01`, and `0.1`.

After each run, `history.history` stores training accuracy and validation accuracy for every epoch. Plotting these values shows both the speed of learning and how much performance fluctuates.

### 3. Reading training and validation curves together

Training accuracy measures performance on images used to update the model. Validation accuracy measures how well the learned patterns apply to held-out images, so it is the main basis for selecting the learning rate.

| Learning rate | Result reported in the lesson |
| --- | --- |
| `0.0001` | Learns slowly and remains below 80% validation accuracy after 10 epochs. |
| `0.001` | Gives better validation accuracy than `0.01` in almost every epoch. |
| `0.01` | Performs better on training data than `0.001`, but generally worse on validation data. |
| `0.1` | Gives the lowest validation performance among the four tested values. |

The gap between training and validation performance is wider at `0.01` than at `0.001`, suggesting more overfitting. The poor result at `0.1` shows that this value worked poorly in this experiment. Diagnosing overfitting also requires examining training performance.

### 4. Choosing from validation performance

The lesson selects **`learning_rate = 0.001`** for subsequent models because it gives better overall validation performance in this experiment. The gap between the curves helps explain model behavior, while validation accuracy remains the main selection criterion.

Validation accuracy can rise and fall between epochs. The best-performing model may therefore occur before training ends. The next lesson uses checkpointing to retain models from those better epochs.

## Checkpointing

**Checkpointing** saves a model or its weights during training. The saved file is called a checkpoint and can be loaded later. Here, checkpoints retain the model from the epoch with the best validation accuracy.

### 1. Why save during training

At the end of each epoch, the model is evaluated on the validation set. Validation accuracy can improve in one epoch and decrease in the next. Saving only after training finishes retains the final model, even if an earlier version performed better.

Checkpointing preserves models when they achieve good performance while training continues for the planned number of epochs.

### 2. Automatic checks and saving with callbacks

A **callback** is code that Keras runs automatically at a specified point during training. This lesson uses `ModelCheckpoint` after each epoch, once validation evaluation is complete.

| Setting | Meaning |
| --- | --- |
| `filepath` | Specifies the save location and filename. The filename can include the epoch number and metric value. |
| `monitor='val_accuracy'` | Uses validation accuracy to decide whether to save. |
| `mode='max'` | Treats higher values as better. When monitoring `val_loss`, use `mode='min'` because lower loss is better. |
| `save_best_only=True` | Saves when the monitored value improves on the previous best. Equal or worse values are skipped. |

**Best** means the best value observed so far. A new record becomes the reference for subsequent epochs.

### 3. Saving the whole model or only its weights

**Whole-model saving** stores the architecture and weights together so the file can be loaded as a model for prediction. **Weights-only saving** stores the learned values. Loading those weights requires a compatible model architecture to be created first.

The lesson demonstrates weights-only saving with `save_weights()`. The `ModelCheckpoint` configuration used in training saves the whole model.

### 4. Reading the saved results

Pass `callbacks=[checkpoint]` to `model.fit()`. Whenever validation accuracy reaches a new best, Keras saves a file. Including the epoch number and score in the filename creates a separate file for each improvement.

In this checkpointing run, the highest validation accuracy is **83.6% at epoch 6**. Later epochs score lower, even though training continues for 10 epochs. The epoch-6 checkpoint is therefore selected using `val_accuracy`.

## Adding More Layers

After tuning the learning rate and adding checkpointing, this lesson changes the architecture. It adds a layer to process the extracted features before prediction and tests how large that layer should be.

### 1. Adding an inner dense layer

The original model uses frozen Xception to extract image features, followed by Global Average Pooling to create a feature vector. That vector goes directly to an output layer that calculates scores for the 10 clothing classes.

The revised model adds an **inner dense layer** between the feature vector and output layer. It learns to combine the extracted features into a new representation, which the final layer uses to calculate class scores.

**Image → Xception → Global Average Pooling → Feature vector → Dense + ReLU → Scores for 10 classes**

### 2. Why the added layer uses ReLU

A dense layer multiplies inputs by weights, adds the results, and adds a bias. Two dense layers without an activation function between them can be combined into a single weight multiplication and bias addition. Their combined calculation therefore still has the form of a single layer.

The inner layer uses **ReLU**, which sets negative values to zero and leaves nonnegative values unchanged. Its formula is `f(x) = max(0, x)`. This introduces nonlinearity, allowing the output layer to use the intermediate representation to learn more complex relationships.

The output layer still produces 10 logits, and the loss function receives them with `from_logits=True`. Softmax can be applied when class probabilities are needed.

### 3. Testing the inner layer size

**Layer size** is the number of **units** in the dense layer. Each unit learns its own weights and produces one output value. A layer with more units therefore has more trainable parameters. Layer size is a hyperparameter chosen before training.

The lesson trains separate models with **10, 100, and 1,000 units**, using a learning rate of `0.001` and 10 epochs for each run. Validation accuracy is compared to determine which size helps with held-out images.

### 4. Interpreting validation results

All three sizes give similar validation accuracy, approximately **78–83%**. The 1,000-unit layer has more parameters, but its validation results are close to those of smaller layers. The lesson keeps **100 units** as the starting point for the next experiments.

The next lesson adds regularization through dropout to see whether the added layer can perform better on unseen images.

## Regularization and Dropout

The added inner dense layer allows more complex combinations of features, but increasing its size gave similar validation results. This lesson tests **dropout**, a regularization technique intended to improve generalization.

### 1. Why models overfit

During training, a model may rely heavily on details that happen to correlate with classes in the training set. Those details can help classify training images, while the same relationships may not hold for unseen images. Training performance that keeps improving while validation performance levels off or declines can indicate overfitting.

Regularization encourages learning patterns that also work on new data. This ability is called **generalization**.

### 2. How dropout works

During training, dropout randomly sets some outputs from the preceding layer to zero temporarily. The selected values can change every time the layer processes data. The next layer must learn to use several features together because any individual feature may be dropped at that step.

The **dropout rate** is the probability that each value is set to zero. A rate of `0.2` means each value has a 20% chance of being dropped during training. The data keeps the same dimensions because the selected positions remain in the vector with zero values. During evaluation or inference, the model uses all positions normally.

### 3. Placing dropout in the model

The lesson places dropout after the inner dense layer with ReLU and before the output layer. It therefore randomly drops feature values calculated by the inner dense layer.

**Feature vector → Dense + ReLU → Dropout → Dense → 10 logits**

Xception continues to extract image features, while the prediction component learns from the values passed through dropout. More training epochs may be needed because only part of that representation is available at each step.

### 4. Testing dropout rates

The experiments use a learning rate of `0.001` and an inner dense layer with 100 units. Each model is trained for **30 epochs**, and validation accuracy is compared throughout training.

| Dropout rate | Result reported in the experiment |
| --- | --- |
| `0.0` | Training accuracy quickly reaches 100%, while validation accuracy stays around 84%. The gap suggests overfitting. |
| `0.2` | Validation accuracy rises slightly above 84% early on, then fluctuates around 83%. |
| `0.5` | Validation accuracy reaches about 85% in one epoch and falls in the next. Several epochs should be considered together. |
| `0.8` | Gives the lowest validation performance among the tested rates, with a large proportion of features dropped at each step. |

The lesson selects **`dropout_rate = 0.2`** for later experiments. It reduces reliance on particular features during training while keeping validation performance close to the model without dropout in this experiment.

## Data Augmentation

Dropout reduces reliance on particular features during training. **Data augmentation** increases the variety of images presented to the model and can also help reduce overfitting.

### 1. How augmentation works

During training, random transformations are applied to existing images. When the model encounters an original image again, its position, orientation, or brightness may differ from the previous version, while its label remains the same. The model therefore practices classification under different conditions and may learn features that transfer better to new images.

Transformations can be combined.

- **Flipping** reverses an image horizontally or vertically.
- **Rotation and shifting** change orientation or move the object within the image.
- **Shearing** skews shapes in the image.
- **Zooming** makes the object appear larger or smaller.
- **Brightness and contrast adjustment** changes lighting levels or the difference between light and dark regions.

### 2. Randomly transforming training images

In this experiment, augmentation is intended for the training set. Validation images receive consistent resizing and preprocessing so scores across epochs can be compared using the same images in the same form.

The video contains a mistake where `train_gen` reads validation images instead of `val_gen`. As a result, random transformations intended for training are also applied to validation images. Scores from that run make it difficult to determine how much augmentation improves performance on unseen images.

### 3. Choosing transformations that fit the task

Examine the variation in training and validation images, including position, orientation, size, and lighting. Choose transformations resembling the variation expected in real use, and check that the original label remains correct after transformation.

The transformation types and their strength are hyperparameters to test. The lesson suggests training for about **10–20 epochs** and comparing validation accuracy against training without that transformation. If results remain close, further training may reveal the trend before a decision is made.

### 4. Considering results and training time

More varied images may require more training epochs. The lesson keeps the previous model settings and trains for **50 epochs**. In the reported run, training accuracy reaches about **95%**, while validation accuracy stays around **70–77%**. These results should be interpreted with the validation preparation error in mind.

Image transformation can also increase preparation time. In this run, the CPU transforms images before each batch goes to the GPU. If the next batch is not ready in time, the GPU waits, increasing training time per epoch.

## Training a Larger Model

Earlier experiments used **150 × 150** images to reduce the time needed for hyperparameter tuning. With settings selected, this lesson increases the input size to **299 × 299**, the original input size used with Xception in the lesson. It combines the hidden layer, dropout, and augmentation from previous experiments.

### 1. Increasing the input image size

Larger images provide more detail, which may help distinguish clothing features. They also require more processing time and resources.

The `make_model()` function receives an `input_size` parameter used by both the input layer and pretrained Xception. This changes the expected image size without changing the rest of the architecture.

This experiment sets `input_size = 299`. Xception remains a frozen feature extractor.

### 2. Preparing images and adjusting augmentation

The data generators resize both training and validation images to **299 × 299**. The lesson reduces augmentation to a few mild transformations.

- **Shearing** slightly skews shapes.
- **Zooming** slightly changes object size with `zoom_range=0.1`.
- **Horizontal flipping** randomly reverses the image from left to right.

These transformations increase training-image variety while preserving labels. Validation images should receive consistent resizing and preprocessing.

The video repeats the earlier mistake of using `train_gen` to read validation images instead of `val_gen`, so validation images also receive random augmentation. Validation accuracy from this experiment needs to be interpreted accordingly.

### 3. Selecting the final model settings

| Hyperparameter | Value |
| --- | --- |
| Input size | 299 × 299 |
| Learning rate | `0.0005` |
| Hidden layer size | 100 units |
| Dropout rate | `0.2` |
| Batch size | 32 |
| Epochs | 50 |

The learning rate is reduced from `0.001` to `0.0005` because validation accuracy fluctuated substantially at the previous value. The model retains a 100-unit dense layer with ReLU and a dropout rate of `0.2` to help reduce overfitting.

### 4. Training and saving the best result

This is called **version 4** of the model. Version 1 used plain transfer learning, version 2 added a hidden layer, version 3 added dropout, and version 4 increases the image size to 299 × 299.

Average training time per step increases from about **0.15 seconds to 0.7 seconds** because more pixels must be processed.

In the initial run without augmentation, training accuracy rose quickly while validation accuracy fluctuated, suggesting overfitting. Augmentation was reintroduced and the learning rate reduced. Model checkpointing retains the model with the highest validation accuracy during training.

### 5. Results of training the larger model

The reported validation accuracy exceeds **81% after the first epoch** and reaches about **88–90%** later in training. Training accuracy rises to about **95%**. Augmentation presents different versions of images across epochs, making it harder to memorize each training image in one fixed form.

The best reported checkpoint occurs at **epoch 13**, with about **90.3% validation accuracy**, saved as `xception_v4_1_13_0.903.h5`.

Because the reported experiment used the wrong validation generator, these results should be evaluated again after correcting it.

### 6. Findings from the experiment

The lesson moves from small-image experiments to a larger-input model using the selected hyperparameters. Higher input resolution provides more detail at the cost of processing time and resources. Dropout, augmentation, and an appropriate learning rate help the model learn from training data and predict new images.

The reported best validation accuracy of **90.3%** is the highest in the lesson so far. The saved model is used in the next lesson.

## Using the Model

The previous lesson trained Xception with 299 × 299 images and saved the checkpoint with the highest validation accuracy. This lesson reloads that model, evaluates it on a test set, and uses it to classify a single clothing image.

### 1. Loading the saved model

The checkpoint is saved in **HDF5 (`.h5`)** format, storing the architecture, weights, and training configuration from `compile()`. It can therefore be loaded without rebuilding and retraining the model.

The lesson loads the checkpoint from epoch 13 with `keras.models.load_model()`. Once loaded, the model can evaluate new data or make predictions immediately.

### 2. Preparing test data

Test images must receive the same resizing and model-specific preprocessing used during training. They are resized to **299 × 299** and processed with Xception's `preprocess_input`.

The lesson uses `ImageDataGenerator` without random augmentation and sets `shuffle=False` to preserve image and label order.

```python
test_gen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

test_ds = test_gen.flow_from_directory(
    './clothing-dataset-small/test',
    target_size=(299, 299),
    batch_size=32,
    shuffle=False
)
```

The test set contains **372 images across 10 classes**, held out to evaluate classification on images not used for training.

### 3. Evaluating the model

Use `model.evaluate()` to calculate test loss and accuracy.

```python
model.evaluate(test_ds)
```

The reported **test loss is about 0.2939**, and **test accuracy is about 89.78%**, close to the previously reported best validation accuracy of 90.3%.

The model performs well on this test set. Similar validation and test accuracy is an encouraging sign of generalization, although it does not establish that the model has no overfitting.

### 4. Predicting one image

The model can also classify a single image. The lesson uses a pants image from the test set and prepares it in the same way as training inputs.

1. Load the image and resize it to 299 × 299.
2. Convert it to a NumPy array for numerical processing.
3. Add a batch dimension, since the model expects batches even when there is only one image.
4. Apply `preprocess_input` before sending it to the model.

The resulting input `X` has shape `(1, 299, 299, 3)`. The first dimension indicates that the batch contains one image.

```python
pred = model.predict(X)
```

The output contains 10 scores for that image, one per clothing class.

### 5. Interpreting predictions

Match the prediction scores with the corresponding class names using `zip()` and `dict()`.

```python
dict(zip(classes, pred[0]))
```

In this experiment, `pants` receives the highest score, about **9.29**, followed by `shorts` at about **3.43**. The remaining classes score lower, so the model correctly predicts pants.

These scores are **logits**. The output layer has no softmax activation, and training used `CategoricalCrossentropy(from_logits=True)`. Comparing logits directly is sufficient to select the highest-scoring class. Apply softmax to obtain class probabilities.

### 6. Findings from the experiment

The lesson covers loading a trained model, preparing test data, evaluating performance, and predicting new images without retraining. The reported test accuracy is approximately **89.78%**, close to the reported validation accuracy of 90.3%, indicating good performance on this dataset.

Images used for prediction need the same preprocessing as training inputs and must match the model's expected input shape.

## Neural Networks and Deep Learning Summary

This module develops a **fashion image classification** model using neural networks and deep learning, from reusing a pretrained model to improving it, saving it, and predicting new images. The project aims to classify uploaded clothing images automatically into **10 categories**.

### 1. Using a pretrained model

The project starts with Xception, a CNN pretrained on ImageNet. Its learned image features can be reused without training the entire model from the beginning.

- **Convolutional layers** extract features such as shapes, edges, and patterns, producing information useful for classification.
- **Dense layers** process those features to calculate scores for each class.

Transfer learning applies knowledge learned from a large dataset to a new dataset, reducing training time and resource requirements.

### 2. Developing and improving the model

Experiments begin with 150 × 150 images to speed up hyperparameter tuning, then move to 299 × 299 for the final model. The development steps include the following.

- **Learning rate tuning** controls weight update size. A higher learning rate does not necessarily improve performance.
- **Model checkpointing** saves models with the highest validation accuracy during training.
- **Adding dense layers** introduces a hidden layer to learn relationships among extracted features before prediction.
- **Dropout** randomly sets some activations to zero during training to reduce reliance on individual features and help limit overfitting.
- **Data augmentation** increases training-image variety through random flipping, zooming, and shearing.

These experiments help select hyperparameters and improve prediction on new images.

### 3. Training the larger model

The final model combines Xception with a hidden layer, dropout, and augmentation using 299 × 299 images. It uses a learning rate of **0.0005**, **100 hidden units**, and a dropout rate of **0.2**. Training is configured for **50 epochs**, with checkpointing to retain the best-performing model.

The reported best validation accuracy is approximately **90.3% at epoch 13**, higher than earlier small-image experiments. The validation-generator issue described in the larger-model lesson applies to this reported score.

### 4. Evaluating and using the model

The model is saved in HDF5 format, preserving the architecture and weights for reuse. `keras.models.load_model()` reloads it, and `model.evaluate()` measures performance on a test set excluded from training.

Reported test accuracy is about **89.78%**, close to the reported validation score of 90.3%. A single-image prediction with `model.predict()` produces 10 logits. In the pants-image test, the `pants` class receives the highest score and the image is classified correctly.

### 5. Further learning

The same approach can be explored with other datasets and models.

- **Other fashion datasets** allow investigation of performance on different data.
- **Albumentations** provides a broader range of image augmentation transformations.
- **Other CNN architectures**, including ResNet50 and MobileNet from `keras.applications`, allow comparison of pretrained models.
- **PyTorch** provides another deep learning framework to study alongside TensorFlow and Keras.

The module's exercise applies image classification to a new dataset for distinguishing **cats and dogs**.

### 6. Module findings

Module 8 covers pretrained CNNs and transfer learning, dense classification layers, hyperparameter tuning, regularization, saving, and reuse on new data. The resulting model classifies 10 clothing categories with approximately **90% test accuracy** and can be loaded from a checkpoint for prediction.

Pretrained models provide a starting point for new tasks, and systematic experiments help improve their performance.
