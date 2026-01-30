# Import necessary libraries
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

if __name__ == '__main__':
    # Load wine dataset
    wine = load_wine()
    X, y = wine.data, wine.target

    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train a Random Forest classifier
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Save the model to a file
    joblib.dump(model, 'wine_model.pkl')
    print("The model training was successful")

    # Get class names for readable output
    class_names = wine.target_names

    # Dummy wine datapoints for testing predictions
    # Features: alcohol, malic_acid, ash, alcalinity_of_ash, magnesium, total_phenols,
    #           flavanoids, nonflavanoid_phenols, proanthocyanins, color_intensity,
    #           hue, od280/od315_of_diluted_wines, proline

    # Dummy wine 1: High alcohol, high proline (typical of class 0)
    dummy_wine_1 = [[14.2, 1.7, 2.4, 15.0, 127, 2.8, 3.0, 0.28, 2.3, 5.6, 1.0, 3.5, 1500]]
    
    # Dummy wine 2: Lower alcohol, moderate features (typical of class 1)
    dummy_wine_2 = [[12.5, 2.5, 2.3, 20.0, 95, 2.0, 1.8, 0.35, 1.5, 3.0, 0.9, 2.5, 600]]

    # Make predictions
    pred_1 = model.predict(dummy_wine_1)
    pred_2 = model.predict(dummy_wine_2)

    # Get prediction probabilities
    prob_1 = model.predict_proba(dummy_wine_1)
    prob_2 = model.predict_proba(dummy_wine_2)

    # Print results
    print("\n--- Test Predictions ---")
    print(f"\nDummy Wine 1: Predicted class = {pred_1[0]} ({class_names[pred_1[0]]})")
    print(f"  Probabilities: {dict(zip(class_names, prob_1[0].round(3)))}")

    print(f"\nDummy Wine 2: Predicted class = {pred_2[0]} ({class_names[pred_2[0]]})")
    print(f"  Probabilities: {dict(zip(class_names, prob_2[0].round(3)))}")