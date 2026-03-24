import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    # ---------------------------------------------------------
    # Step 1: Data Collection
    # ---------------------------------------------------------
    print("Step 1: Loading Dataset...")
    # Loading the Breast Cancer Wisconsin dataset (commonly found on Kaggle)
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target
    
    # Save the dataset to a CSV file to meet submission criteria
    dataset_filename = 'cancer_dataset.csv'
    df.to_csv(dataset_filename, index=False)
    print(f"Dataset saved as {dataset_filename}")

    # Features and Labels
    X = df.drop('target', axis=1)
    y = df['target']

    # ---------------------------------------------------------
    # Step 2: Preprocessing
    # ---------------------------------------------------------
    print("\nStep 2: Preprocessing Data...")
    # Check for missing values (None in this dataset, but standard practice to check)
    if X.isnull().sum().any():
        X = X.fillna(X.mean())

    # Splitting into training and test sets
    # We use 80% for training and 20% as a holdout validation set
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Normalization (Standardization) to handle scale and outliers effectively
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("Data normalized successfully.")

    # ---------------------------------------------------------
    # Step 3: Model Building
    # ---------------------------------------------------------
    print("\nStep 3: Building the ANN Model...")
    # Building a Sequential ANN Model
    model = tf.keras.models.Sequential([
        # Input layer and first hidden layer with 16 neurons and ReLU activation
        tf.keras.layers.Dense(16, activation='relu', input_shape=(X_train_scaled.shape[1],)),
        # Dropout layer to prevent overfitting (Improvement step)
        tf.keras.layers.Dropout(0.2),
        # Second hidden layer with 8 neurons
        tf.keras.layers.Dense(8, activation='relu'),
        # Output layer with 1 neuron and Sigmoid activation for binary classification
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])

    # Compiling the model
    # Using Adam optimizer and Binary Crossentropy loss for binary classification
    model.compile(optimizer='adam',
                  loss='binary_crossentropy',
                  metrics=['accuracy', tf.keras.metrics.Precision(name='precision'), tf.keras.metrics.Recall(name='recall')])
    
    model.summary()

    # ---------------------------------------------------------
    # Step 4: Training
    # ---------------------------------------------------------
    print("\nStep 4: Training the Model...")
    # Using EarlyStopping to halt training when validation loss stops improving
    early_stop = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

    # Train the model while monitoring learning on the validation set
    history = model.fit(
        X_train_scaled, y_train,
        epochs=100,
        batch_size=16,
        validation_split=0.2, # Internal validation during training
        callbacks=[early_stop],
        verbose=1
    )

    # ---------------------------------------------------------
    # Plotting Learning Rate, Loss Function, and Metrics
    # ---------------------------------------------------------
    plt.figure(figsize=(12, 5))
    
    # Loss Curve
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    
    # Accuracy Curve
    plt.subplot(1, 2, 2)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.tight_layout()
    plt.savefig('learning_curve.png')
    print("Learning curves saved as learning_curve.png")

    # ---------------------------------------------------------
    # Step 5: Evaluation
    # ---------------------------------------------------------
    print("\nStep 5: Evaluating Model on Holdout Set...")
    # Evaluate the model on the unseen test set
    y_pred_probs = model.predict(X_test_scaled)
    y_pred = (y_pred_probs > 0.5).astype(int).flatten()

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print("\n--- Evaluation Metrics ---")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Malignant', 'Benign']))

    # Write evaluation metrics to a text file to be included in the report
    with open('evaluation_metrics.txt', 'w') as f:
        f.write("--- Evaluation Metrics ---\n")
        f.write(f"Accuracy:  {acc:.4f}\n")
        f.write(f"Precision: {prec:.4f}\n")
        f.write(f"Recall:    {rec:.4f}\n")
        f.write(f"F1-Score:  {f1:.4f}\n\n")
        f.write("Classification Report:\n")
        f.write(classification_report(y_test, y_pred, target_names=['Malignant', 'Benign']))

    # ---------------------------------------------------------
    # Step 6: Improvement (Conceptualize and Document)
    # ---------------------------------------------------------
    # The improvements (like Dropout layers, EarlyStopping, and StandardScaler)
    # have been incorporated into the steps above.

    print("\nProcess Complete. Model metrics saved.")

if __name__ == "__main__":
    main()
