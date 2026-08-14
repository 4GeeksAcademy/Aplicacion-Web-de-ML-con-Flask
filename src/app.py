from flask import Flask, render_template, request
from utils import cargar_modelo, predecir

app = Flask(__name__)

# Cargar el modelo una sola vez al iniciar la app (no en cada request)
model, scaler, metadata = cargar_modelo()
feature_names = metadata['feature_names']


@app.route('/', methods=['GET', 'POST'])
def index():
    resultado = None

    if request.method == 'POST':
        try:
            # Recoger los 8 valores del formulario y convertirlos a float
            datos = {feat: float(request.form[feat]) for feat in feature_names}
            resultado = predecir(datos, model, scaler, metadata)
        except (KeyError, ValueError) as e:
            resultado = {'error': f'Datos inválidos: {e}'}

    return render_template('index.html', feature_names=feature_names, resultado=resultado)


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=3000)