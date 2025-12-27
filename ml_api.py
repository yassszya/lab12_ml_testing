from flask import Flask, request, jsonify
import pandas as pd
from ml_pipeline import MLPipeline
import joblib
import os
from datetime import datetime
import logging

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
pipeline = MLPipeline()


# Загружаем модель при старте приложения
def load_model_on_startup():
    """Загружаем модель при старте приложения"""
    logger.info("🚀 Загружаем ML модель...")
    success = pipeline.load_model('model')
    if success:
        logger.info("✅ Модель готова к работе")
    else:
        logger.warning("❌ Не удалось загрузить модель. Нужно сначала обучить модель.")


# Вызываем загрузку модели сразу
load_model_on_startup()


@app.route('/health', methods=['GET'])
def health_check():
    """Проверка здоровья API"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'model_loaded': pipeline.model is not None,
        'api_version': '1.0',
        'framework': 'Flask 3.0.0'
    })


@app.route('/predict', methods=['POST'])
def predict():
    """Эндпоинт для предсказаний"""
    try:
        # Получаем данные из запроса
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No data provided'}), 400

        # Проверяем что модель загружена
        if pipeline.model is None:
            return jsonify({'error': 'Model not loaded. Train model first.'}), 503

        # Делаем предсказание
        predictions = pipeline.predict(data)

        # Формируем ответ
        response = {
            'predictions': predictions,
            'timestamp': datetime.now().isoformat(),
            'model_version': '1.0',
            'status': 'success'
        }
        return jsonify(response)

    except Exception as e:
        logger.error(f"Error in predict endpoint: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """Эндпоинт для батчевых предсказаний"""
    try:
        data = request.get_json()
        if not data or 'customers' not in data:
            return jsonify({'error': 'No customers data provided'}), 400

        customers = data['customers']
        if not isinstance(customers, list):
            return jsonify({'error': 'Customers should be a list'}), 400

        # Проверяем что модель загружена
        if pipeline.model is None:
            return jsonify({'error': 'Model not loaded'}), 503

        # Делаем предсказания
        predictions = pipeline.predict(customers)

        response = {
            'predictions': predictions,
            'total_customers': len(customers),
            'timestamp': datetime.now().isoformat(),
            'status': 'success'
        }
        return jsonify(response)

    except Exception as e:
        logger.error(f"Error in batch_predict endpoint: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/model_info', methods=['GET'])
def model_info():
    """Информация о модели"""
    if pipeline.model is None:
        return jsonify({'error': 'Model not loaded'}), 503

    feature_importance = None
    if hasattr(pipeline.model, 'feature_importances_'):
        feature_importance = dict(zip(pipeline.feature_columns,
                                      pipeline.model.feature_importances_))

    return jsonify({
        'feature_columns': pipeline.feature_columns,
        'target_column': pipeline.target_column,
        'num_features': len(pipeline.feature_columns),
        'feature_importance': feature_importance,
        'model_type': type(pipeline.model).__name__,
        'model_params': pipeline.model.get_params() if hasattr(pipeline.model, 'get_params') else {}
    })


@app.route('/train', methods=['POST'])
def train_model():
    """Эндпоинт для обучения модели (опционально)"""
    try:
        # В реальном API здесь был бы код для обучения
        # Но для простоты просто загружаем существующую модель
        success = pipeline.load_model('model')

        if success:
            return jsonify({
                'status': 'success',
                'message': 'Model trained/loaded successfully',
                'timestamp': datetime.now().isoformat()
            })
        else:
            return jsonify({
                'status': 'error',
                'message': 'Failed to load model. Train model first using ml_pipeline.py'
            }), 500

    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    logger.info("🎯 Запускаем ML API...")
    logger.info("📚 Доступные эндпоинты:")
    logger.info("  GET  /health        - Проверка здоровья")
    logger.info("  POST /predict       - Предсказание для одного клиента")
    logger.info("  POST /batch_predict - Предсказание для нескольких клиентов")
    logger.info("  GET  /model_info    - Информация о модели")
    logger.info("  POST /train         - Обучение/загрузка модели")
    logger.info("\n🌐 API доступен по адресу: http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)