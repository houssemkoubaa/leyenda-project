import os
import matplotlib.pyplot as plt
from PIL import Image, UnidentifiedImageError


class DatasetVisualizer:
    def __init__(self):
        pass

    def visualize_dataset_samples(self, train_ds, class_names):
        """
        Affiche un échantillon d'images du dataset.
        Args:
            train_ds: Dataset TensorFlow contenant les images et les labels.
            class_names: Liste des noms des classes.
        """
        plt.figure(figsize=(9, 9))

        # Prendre un seul batch de données
        for images, labels in train_ds.take(1):
            # Parcourir jusqu'à 9 images
            for i in range(min(9, len(images))):
                try:
                    # Extraire l'image et son label
                    image = images[i].numpy()
                    label = labels[i].numpy()

                    # Vérifier si l'image est dans la plage [0, 1] ou [0, 255]
                    # Si les valeurs des pixels sont dans [0, 255]
                    if image.max() > 1.0:
                        image = image.astype("float32") / 255.0

                    # Créer un sous-plot pour chaque image
                    ax = plt.subplot(3, 3, i + 1)
                    plt.imshow(image)  # Afficher l'image
                    # Ajouter le nom de la classe comme titre
                    plt.title(class_names[label])
                    plt.axis("off")  # Désactiver les axes

                except Exception as e:
                    # Afficher un message d'erreur si une image est invalide
                    print(f"Erreur lors de l'affichage de l'image {i}: {e}")

        # Ajouter un titre global et ajuster la mise en page
        plt.suptitle("Échantillon d'images du dataset")
        plt.tight_layout()
        plt.show()

    def visualize_training_history(self, history):
        """Affiche les courbes d'apprentissage"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        # Courbe de précision
        ax1.plot(history.history['accuracy'], label='Training Accuracy')
        ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('Accuracy du modèle')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True)

        # Courbe de loss
        ax2.plot(history.history['loss'], label='Training Loss')
        ax2.plot(history.history['val_loss'], label='Validation Loss')
        ax2.set_title('Loss du modèle')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True)

        plt.tight_layout()
        plt.show()
