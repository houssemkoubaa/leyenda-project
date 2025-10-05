import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras import layers
from tensorflow import keras
import os
from PIL import Image, UnidentifiedImageError
import matplotlib.pyplot as plt
import imghdr


class Dataset:

    data_dir = "/root/binary_dataset"
    img_height = 224
    img_width = 224
    batch_size = 32

    def __init__(self):
        pass

    def clean_and_prepare_dataset(self):
        """Méthode unifiée pour nettoyer et préparer le dataset"""
        print("🧹 Nettoyage du dataset en cours...")
        self.remove_non_image_files(self.data_dir)
        removed_count = self.clean_dataset(self.data_dir)
        print(f"✅ Nettoyage terminé : {removed_count} images corrompues supprimées")

        # Chargement des données
        train_ds, val_ds = self.load_data(
            self.data_dir, self.img_height, self.img_width, self.batch_size)

        # Prétraitement et augmentation
        train_ds, val_ds = self.preprocess_and_augment(train_ds, val_ds)
        return train_ds, val_ds

    def load_data(self, data_dir=None, img_height=None, img_width=None, batch_size=None):
        """Charge les données avec des paramètres par défaut"""
        data_dir = data_dir or self.data_dir
        img_height = img_height or self.img_height
        img_width = img_width or self.img_width
        batch_size = batch_size or self.batch_size

        train_ds = tf.keras.utils.image_dataset_from_directory(
            data_dir,
            validation_split=0.2,
            subset="training",
            seed=123,
            image_size=(img_height, img_width),
            batch_size=batch_size,
        )

        val_ds = tf.keras.utils.image_dataset_from_directory(
            data_dir,
            validation_split=0.2,
            subset="validation",
            seed=123,
            image_size=(img_height, img_width),
            batch_size=batch_size,
        )
        return train_ds, val_ds

    def preprocess_and_augment(self, train_ds, val_ds):
        # Normalisation
        normalization_layer = layers.Rescaling(1./255)
        train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
        val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))

        # Redimensionnement explicite
        resize_layer = layers.Resizing(self.img_height, self.img_width)
        train_ds = train_ds.map(lambda x, y: (resize_layer(x), y))
        val_ds = val_ds.map(lambda x, y: (resize_layer(x), y))

        # Augmentation des données uniquement pour l'entraînement
        data_augmentation = keras.Sequential([
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
        ])
        train_ds = train_ds.map(lambda x, y: (
            data_augmentation(x, training=True), y))

        # Optimisation des performances
        train_ds = train_ds.shuffle(500).cache().prefetch(
            buffer_size=tf.data.AUTOTUNE)
        val_ds = val_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)

        return train_ds, val_ds

    def clean_dataset(self, directory):
        """
        Parcourt un répertoire et supprime les images corrompues de manière agressive.
        Retourne le nombre d'images supprimées.
        """
        removed_count = 0
        
        for subdir, _, files in os.walk(directory):
            for file in files:
                path = os.path.join(subdir, file)
                should_remove = False
                
                try:
                    # Étape 1 : Vérifier que c'est bien une image
                    img_type = imghdr.what(path)
                    if img_type is None:
                        print(f"❌ Fichier non-image détecté : {path}")
                        should_remove = True
                    else:
                        # Étape 2 : Ouvrir et vérifier l'intégrité
                        with Image.open(path) as img:
                            img.verify()
                        
                        # Étape 3 : Réouvrir et charger complètement l'image
                        # (verify() ferme le fichier, il faut le rouvrir)
                        with Image.open(path) as img:
                            img.load()  # Force le chargement complet
                            
                            # Étape 4 : Vérifier les dimensions
                            if img.size[0] < 10 or img.size[1] < 10:
                                print(f"❌ Image trop petite : {path} ({img.size})")
                                should_remove = True
                            
                            # Étape 5 : Vérifier le mode de couleur
                            if img.mode not in ['RGB', 'L', 'RGBA']:
                                print(f"⚠️ Mode de couleur inhabituel : {path} ({img.mode})")
                                # Tenter de convertir en RGB
                                try:
                                    img_rgb = img.convert('RGB')
                                    img_rgb.save(path, 'JPEG', quality=95)
                                    print(f"✅ Image convertie en RGB : {path}")
                                except Exception as e:
                                    print(f"❌ Impossible de convertir : {path} ({e})")
                                    should_remove = True
                
                except (UnidentifiedImageError, OSError, IOError, SyntaxError) as e:
                    print(f"❌ Image corrompue détectée : {path} ({type(e).__name__})")
                    should_remove = True
                except Exception as e:
                    print(f"❌ Erreur inattendue : {path} ({e})")
                    should_remove = True
                
                # Supprimer le fichier si nécessaire
                if should_remove:
                    try:
                        os.remove(path)
                        removed_count += 1
                        print(f"🗑️ Supprimé : {path}")
                    except Exception as e:
                        print(f"⚠️ Impossible de supprimer : {path} ({e})")
        
        return removed_count

    def remove_non_image_files(self, directory):
        """
        Supprime les fichiers qui ne sont pas des images basés sur leurs extensions.
        """
        # Liste des extensions d'images valides
        valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff"}

        for subdir, _, files in os.walk(directory):
            for file in files:
                path = os.path.join(subdir, file)
                # Récupérer l'extension du fichier
                ext = os.path.splitext(file)[1].lower()

                if ext not in valid_extensions:
                    print(f"Fichier avec extension invalide détecté : {path}")
                    os.remove(path)
