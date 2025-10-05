import tensorflow as tf
from tensorflow.keras import layers
from tensorflow import keras
import matplotlib.pyplot as plt


class Model:
    def __init__(self):
        pass

    def build_model(self, img_height=224, img_width=224, num_classes=2):
        """Construit le modèle CNN"""
        model = keras.Sequential([
            layers.Input(shape=(img_height, img_width, 3)),
            layers.Conv2D(32, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(num_classes, activation='softmax')
        ])
        return model

    def compile_model(self, model, optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy']):
        model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=metrics
        )
        return model

    def train_model(self, model, train_ds, val_ds, epochs=10, checkpoint_path="model_checkpoint.weights.h5", log_dir="/root/projet/logs"):

        tensorboard_cb = keras.callbacks.TensorBoard(
            log_dir=log_dir,      # dossier pour stocker les logs
            histogram_freq=1,     # enregistre les distributions des poids
            write_images=True     # permet d’afficher des images dans TensorBoard
        )

        # Callback to save weights during training
        checkpoint_cb = keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            save_weights_only=True,
            save_best_only=True,
            monitor='val_loss',
            verbose=1
        )
        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epochs,
            callbacks=[checkpoint_cb, tensorboard_cb]
        )
        return history

    def view_performance(self, history):
        acc = history.history['accuracy']
        val_acc = history.history['val_accuracy']

        loss = history.history['loss']
        val_loss = history.history['val_loss']

        epochs_range = range(len(acc))

        plt.figure(figsize=(12, 6))
        plt.subplot(1, 2, 1)
        plt.plot(epochs_range, acc, label='Training Accuracy')
        plt.plot(epochs_range, val_acc, label='Validation Accuracy')
        plt.legend(loc='lower right')
        plt.title('Training and Validation Accuracy')

        plt.subplot(1, 2, 2)
        plt.plot(epochs_range, loss, label='Training Loss')
        plt.plot(epochs_range, val_loss, label='Validation Loss')
        plt.legend(loc='upper right')
        plt.title('Training and Validation Loss')
        plt.show()

    def save_model(self, model, filepath):
        """
        Saves the model to the specified filepath.

        Args:
            model: The Keras model to save.
            filepath: Path to save the model. If the filepath ends with '.h5' or '.keras', the model is saved in HDF5 format.
                      Otherwise, the TensorFlow SavedModel format is used.
        """
        model.save(filepath)

    def save_weights(self, model, filepath):
        """
        Saves only the weights of the model to the specified filepath.

        Args:
            model: The Keras model whose weights will be saved.
            filepath: Path to save the weights file (e.g., 'weights.h5').
        """
        model.save_weights(filepath)
