from fastapi import FastAPI
import uvicorn
from pydantic import BaseModel
import joblib

employee_app = FastAPI()

model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')

class EmployeeSchema(BaseModel):
    Age: float
    BusinessTravel: str
    Department: str
    DistanceFromHome: float
    Education: float
    EducationField: str
    EnvironmentSatisfaction: float
    Gender: int
    JobInvolvement: float
    JobLevel: float
    JobRole: str
    JobSatisfaction: float
    MaritalStatus: str
    MonthlyIncome: float
    NumCompaniesWorked: float
    OverTime: int
    PercentSalaryHike: float
    RelationshipSatisfaction: float
    TotalWorkingYears: float
    TrainingTimesLastYear: float
    WorkLifeBalance: float
    YearsAtCompany: float
    YearsInCurrentRole: float
    YearsSinceLastPromotion: float
    YearsWithCurrManager: float

@employee_app.post('/predict/')
async def predict(employee: EmployeeSchema):
    print(employee)
    employee_dict = employee.dict()
    print(employee_dict)

    new_business_travel = employee_dict.pop('BusinessTravel')

    new_business_travel1_0 = [
        1 if new_business_travel == 'Frequently' else 0,
        1 if new_business_travel == 'Rarely' else 0,
    ]

    new_department = employee_dict.pop('Department')

    new_department1_0 = [
        1 if new_department == 'Research & Development' else 0,
        1 if new_department == 'Sales' else 0,
    ]

    new_education_field = employee_dict.pop('EducationField')

    new_new_education_field1_0 = [
        1 if new_education_field == 'Life Sciences' else 0,
        1 if new_education_field == 'Marketing' else 0,
        1 if new_education_field == 'Medical' else 0,
        1 if new_education_field == 'Other' else 0,
        1 if new_education_field == 'Technical Degree' else 0,
    ]

    new_job_role = employee_dict.pop('JobRole')

    new_job_role1_0 = [
        1 if new_job_role == 'Human Resources' else 0,
        1 if new_job_role == 'Laboratory Technician' else 0,
        1 if new_job_role == 'Manager' else 0,
        1 if new_job_role == 'Manufacturing Director' else 0,
        1 if new_job_role == 'Research Director' else 0,
        1 if new_job_role == 'Research Scientist' else 0,
        1 if new_job_role == 'Sales Executive' else 0,
        1 if new_job_role == 'Sales Representative' else 0,
    ]

    new_marital_status = employee_dict.pop('MaritalStatus')

    new_new_marital_status1_0 = [
        1 if new_marital_status == 'Married' else 0,
        1 if new_marital_status == 'Single' else 0,
    ]

    features = list(employee_dict.values()) + new_business_travel1_0 + new_department1_0 + new_new_education_field1_0 + new_job_role1_0 + new_new_marital_status1_0
    print(features)

    scaled = scaler.transform([features])
    print(model.predict(scaled))
    print(model.predict(scaled)[0])
    pred = model.predict(scaled)[0]
    print(model.predict_proba(scaled))
    print(model.predict_proba(scaled)[0][1])

    prob = model.predict_proba(scaled)[0][1]

    return {"approved": (pred), "probability": round(prob, 2)}


if __name__ == '__main__':
    uvicorn.run(employee_app, host="127.0.0.1", port=8001)
