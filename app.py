from flask import Flask, render_template, request, jsonify
import torch
import torch.nn as nn
import pandas as pd

app = Flask(__name__)

# Definisi arsitektur model HARUS sama dengan saat training di Colab
class RentalPriceModel(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
    def forward(self, x):
        return self.net(x)

# Load file .pth saat aplikasi web dijalankan
import sys
import pickle
import sklearn.compose._column_transformer as _ct

class _RemainderColsList(list):
    pass

if not hasattr(_ct, "_RemainderColsList"):
    _ct._RemainderColsList = _RemainderColsList

sys.modules.setdefault("sklearn.compose._column_transformer", _ct)
setattr(sys.modules.get("__main__", object()), "_RemainderColsList", _RemainderColsList)
checkpoint = torch.load('model_sewa_mobil.pth', map_location=torch.device('cpu'), weights_only=False)
preprocessor = checkpoint['preprocessor']
model = RentalPriceModel(checkpoint['input_dim'])
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    input_df = pd.DataFrame([{
        'make': data['make'],
        'vehicle_type': data['vehicle_type'],
        'year': int(data['year']),
        'transmission': data['transmission'],
        'fuel_type': data['fuel_type'],
        'rating': float(data['rating']),
        'rentertripstaken': int(data['rentertripstaken'])
    }])

    # Transformasi input & inferensi model PyTorch
    X_processed = preprocessor.transform(input_df)
    if hasattr(X_processed, "toarray"):
        X_processed = X_processed.toarray()
    X_tensor = torch.tensor(X_processed, dtype=torch.float32)

    with torch.no_grad():
        pred_scaled = model(X_tensor).item()

    # Kembalikan ke satuan Rupiah & bulatkan ke ribuan terdekat
    predicted_price = round((pred_scaled * 100000) / 1000) * 1000
    min_price = round(predicted_price * 0.92 / 1000) * 1000
    max_price = round(predicted_price * 1.08 / 1000) * 1000

    return jsonify({
        'rate_daily': predicted_price,
        'min_price': min_price,
        'max_price': max_price
    })

if __name__ == '__main__':
    app.run(debug=True)