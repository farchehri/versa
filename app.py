# app.py (add imports + register)
from flask import Flask
from flask_cors import CORS
from blueprints.segments import segments_bp
from blueprints.simulation import simulation_bp
from blueprints.insights import insights_bp
from blueprints.forecast import forecast_bp
from blueprints.anomalies import anomalies_bp
from blueprints.recommendations import recommendations_bp

app = Flask(__name__)
CORS(app)

# Register blueprints
app.register_blueprint(segments_bp)
app.register_blueprint(simulation_bp)
app.register_blueprint(insights_bp)
app.register_blueprint(forecast_bp)
app.register_blueprint(anomalies_bp)
app.register_blueprint(recommendations_bp)

@app.route("/")
def health():
    return ".", 200

if __name__ == "__main__":
    app.run(debug=True)
