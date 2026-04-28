import argparse
import json
import numpy as np
from PIL import Image
import os

# Suppress TensorFlow logging output for a cleaner command line experience
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
import tensorflow_hub as hub
tf.get_logger().setLevel('ERROR')

def process_image(image):
    """Scales, resizes, and normalizes a numpy array image for the model."""
    image = tf.convert_to_tensor(image, dtype=tf.float32)
    image = tf.image.resize(image, (224, 224))
    image /= 255.0
    return image.numpy()

def predict(image_path, model, top_k):
    """Predicts the top K classes for an image using a trained model."""
    # Load and process the image
    im = Image.open(image_path)
    test_image = np.asarray(im)
    processed_image = process_image(test_image)
    
    # Expand dimensions to create a batch size of 1
    expanded_image = np.expand_dims(processed_image, axis=0)
    
    # Run inference
    predictions = model.predict(expanded_image, verbose=0)
    
    # Extract top K probabilities and indices
    probs, indices = tf.math.top_k(predictions, k=top_k)
    
    return probs.numpy()[0].tolist(), indices.numpy()[0].tolist()

def main():
    # 1. Set up argparse to accept command line inputs
    parser = argparse.ArgumentParser(description="Predict flower class from an image.")
    
    # Positional arguments (Required)
    parser.add_argument('image_path', type=str, help='Path to the image file (e.g., ./test_images/orchid.jpg)')
    parser.add_argument('saved_model', type=str, help='Path to the saved Keras model (e.g., my_model.h5)')
    
    # Optional arguments
    parser.add_argument('--top_k', type=int, default=1, help='Return top K most likely classes (default: 1)')
    parser.add_argument('--category_names', type=str, help='Path to a JSON file mapping labels to flower names')
    
    args = parser.parse_args()

    # 2. Load the trained model
    print("Loading model...")
    # custom_objects is required because we used a TensorFlow Hub layer
    model = tf.keras.models.load_model(args.saved_model, custom_objects={'KerasLayer': hub.KerasLayer})
    
    # 3. Make predictions
    print(f"Predicting top {args.top_k} classes for {args.image_path}...")
    probs, classes = predict(args.image_path, model, args.top_k)
    
    # 4. Map to flower names if JSON file is provided
    if args.category_names:
        with open(args.category_names, 'r') as f:
            class_names = json.load(f)
        
        # Convert class indices to strings to match JSON keys
        names = [class_names[str(cls)] for cls in classes]
    else:
        # If no JSON provided, just use the class indices
        names = [str(cls) for cls in classes]
        
    # 5. Print out the results cleanly
    print("\n" + "="*30)
    print("      PREDICTION RESULTS      ")
    print("="*30)
    for i in range(len(probs)):
        print(f"{i+1}. {names[i].title()} (Probability: {probs[i]*100:.2f}%)")
    print("="*30 + "\n")

if __name__ == '__main__':
    main()