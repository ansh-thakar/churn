# Base Image
FROM python:3.11-slim


# Workdir
WORKDIR /app
# Copy
COPY  requirements.txt . 

COPY app.py bank_churn_model.joblib ./

# Run
RUN pip install -r requirements.txt

# Port
EXPOSE 8501

# Command
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
