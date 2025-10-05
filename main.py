from data_visualizer import DatasetVisualizer
from dataset import Dataset
from models import Model


def main():

   # --- Préparation des données unifiée ---
    dataset = Dataset()
    train_ds, val_ds = dataset.clean_and_prepare_dataset()
    train_ds, val_ds = dataset.preprocess_and_augment(train_ds, val_ds)

    # --- Visualisation ---
    visualizer = DatasetVisualizer()
    visualizer.visualize_dataset_samples(
        train_ds, class_names=['photo', 'nonphoto'])

    # --- Construction et entraînement du modèle ---
    model_class = Model()
    model = model_class.build_model()
    model = model_class.compile_model(model)
    history = model_class.train_model(model, train_ds, val_ds, epochs=10)

    # --- Visualisation et sauvegarde ---
    model_class.view_performance(history)
    model_class.save_weights(model, "weights/binary_classifier.h5")
    print("✅ Modèle sauvegardé dans binary_classifier.h5")


if __name__ == "__main__":
    main()
