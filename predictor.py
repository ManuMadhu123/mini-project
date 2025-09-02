from PIL import Image
import io
from keras.preprocessing.image import load_img, img_to_array
import keras
import numpy as np

calories = {
    'tiramisu': 'Tiramisu - 240 calories per 100g',
    'sushi': 'Sushi - 45 calories per 100g',
    'ramen': 'Ramen - 68 calories per 100g',
    'french_toast': 'French Toast - 268 calories per 100g',
    'falafel': 'Falafel - 333 calories per 100g',
    'edamame': 'Edamame - 122 calories per 100g',
    'cannoli': 'Cannoli - 344 calories per 100g',
    'bibimbap': 'Bibimbap - 250 calories per 100g',
    'apple_pie': 'Apple Pie - 237 calories per 100g',
    'ice_cream': 'Ice Cream - 207 calories per 100g'
}

model_path = "best_model.keras"
model = keras.models.load_model(model_path)

def predict_cal(file):
    image_data = io.BytesIO(file.read())
    image = Image.open(image_data)
    image = image.resize((224, 224))
    image = img_to_array(image)
    image = image / 255.0
    image = np.expand_dims(image, axis=0)

    predictions = model.predict(image)
    predicted_class_index = np.argmax(predictions)
    return predicted_class_index

from flask import Flask, render_template, request, jsonify, send_from_directory, url_for

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('home_page.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'result': 'No file part'})

    file = request.files['file']

    if file.filename == '':
        return jsonify({'result': 'No selected file'})

    predicted_class_index = predict_cal(file)

    food_items = list(calories.keys())
    if 0 <= predicted_class_index < len(food_items):
        predicted_food = food_items[predicted_class_index]
        calorie_count = calories[predicted_food]
        return jsonify({'result': f'Predicted food: {predicted_food} - {calorie_count}'})
    else:
        return jsonify({'result': 'Invalid prediction'})

@app.route('/cal.png')
def serve_image(filename = "cal.png"):
    return send_from_directory('', filename)

if __name__ == '__main__':
    app.run()