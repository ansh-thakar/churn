from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,Field ,computed_field
from typing import Annotated,Literal,Optional
from fastapi.responses import JSONResponse
import json
import joblib
import pandas as pd

class UserInput(BaseModel):
    Geography :Annotated[str,Field(...,description='Country Of Customer',example=['France'])]          
    Gender :Annotated[str,Field(...,description='Gender of The Customer')]
    Age:Annotated[int,Field(...,description='Age of The Customer')]
    Tenure:Annotated[int,Field(...,description='No of Years in This Company',example=[4])]              
    Balance:Annotated[float,Field(...,description='Customer Account Balance')]          
    NumOfProducts:Annotated[int,Field(...,description='No of Products Customer Use of This Company')]    
    HasCrCard:Annotated[int,Field(...,description='Customer Have Credit Card?',example=[1,0])]
    IsActiveMember:Annotated[int,Field(...,description='Is the Customer Active Member of Company',example=[1,0])]     
    EstimatedSalary:Annotated[float,Field(...,description='Salary Of Customer Monthly')]
    CreditScore:Annotated[int,Field(...,description='Credit Score of Customer')]

app = FastAPI(
    title="Churn Prediction Service",
    description="FastAPI endpoint receiving pre-engineered feature vectors from Streamlit.",
    version="1.0.0",
)
def load_model():
    artifact = joblib.load(r"C:\Users\Ansht\Downloads\churn\model\bank_churn_model.joblib")
    print(artifact.keys())  # Check terminal if 'model' gives a KeyError
    return artifact["model"]


@app.get('/')
def home():
    return {'message':'Bank Churn Model API Service', 
           'ML Model Version':1.78}

@app.get('/health')
def health_check():
    if load_model() is None:
        return {'message':'Model Not Initalised'}
    else:
        return {'message':'Bank Churn Api Working Succesfully!!'}
             


@app.post('/predict')
def predict(data:UserInput):
    model=load_model()
    input_df=pd.DataFrame([{
        'Geography':data.Geography,
        'Gender': data.Gender,
        'Age':data.Age,
        'Tenure':data.Tenure,
        'Balance':data.Balance,
        'NumOfProducts':data.NumOfProducts,
        'HasCrCard':data.HasCrCard,
        'IsActiveMember':data.IsActiveMember,
        'EstimatedSalary':data.EstimatedSalary,
        'CreditScore':data.CreditScore
    }])
    output=model.predict(input_df)

    return JSONResponse(status_code=200,content= {'Churn':int(output[0])})
