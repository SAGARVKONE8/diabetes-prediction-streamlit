# IMPORT STATEMENTS
import streamlit as st 
import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt 
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier 
from sklearn.model_selection import train_test_split 
from sklearn.metrics import accuracy_score

# READ DATA
df = pd.read_csv('diabetes.csv') 

# HEADINGS
st.title('Diabetes Checkup') 
st.sidebar.header('Patient Data') 
st.subheader('Training Data Stats') 
st.write(df.describe())

# FEATURE AND TARGET SPLIT
x = df.drop(['Outcome'], axis=1) 
y = df['Outcome']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=0) 

# FUNCTION TO COLLECT USER DATA
def user_report():
    pregnancies = st.sidebar.slider('Pregnancies', 0, 17, 3)
    glucose = st.sidebar.slider('Glucose', 0, 200, 120)
    bp = st.sidebar.slider('Blood Pressure', 0, 122, 70)
    skinthickness = st.sidebar.slider('Skin Thickness', 0, 100, 20)
    insulin = st.sidebar.slider('Insulin', 0, 846, 79)
    bmi = st.sidebar.slider('BMI', 0.0, 67.1, 20.0)
    dpf= st.sidebar.slider('Diabetes Pedigree Function', 0.0, 2.42, 0.47)
    age = st.sidebar.slider('Age', 21, 88, 33) 

    user_data = {
        'Pregnancies': pregnancies,
        'Glucose': glucose,
        'BloodPressure': bp,
        'SkinThickness': skinthickness,
        'Insulin': insulin,
        'BMI': bmi,
        'DiabetesPedigreeFunction': dpf,
        'Age': age
    }

    report_data = pd.DataFrame(user_data, index=[0]) 
    return report_data

# USER DATA
user_data = user_report() 
st.subheader('Patient Data') 
st.write(user_data)

# MODEL TRAINING
rf = RandomForestClassifier() 
rf.fit(x_train, y_train)

user_result = rf.predict(user_data) 

# COLOR SETUP
color = 'blue' if user_result[0] == 0 else 'red' 

# PLOT FUNCTION
def plot_compare(feature, palette, y_ticks_range): 
    st.header(f'{feature} Graph (Others vs Yours)') 
    fig = plt.figure()
    
    sns.scatterplot(x='Age', y=feature, data=df, hue='Outcome', palette=palette) 
    sns.scatterplot(x=user_data['Age'], y=user_data[feature], s=150, color=color)
    
    plt.xticks(np.arange(10, 100, 5)) 
    plt.yticks(np.arange(*y_ticks_range)) 
    plt.title('0 - Healthy & 1 - Diabetic') 
    
    st.pyplot(fig)

# VISUALIZATIONS
st.title('Visualised Patient Report') 
plot_compare('Pregnancies', 'Greens', (0, 20, 2))
plot_compare('Glucose', 'magma', (0, 220, 10))
plot_compare('BloodPressure', 'Reds', (0, 130, 10))
plot_compare('SkinThickness', 'Blues', (0, 110, 10))
plot_compare('Insulin', 'rocket', (0, 900, 50))
plot_compare('BMI', 'rainbow', (0, 70, 5))
plot_compare('DiabetesPedigreeFunction', 'YlOrBr', (0, 3, 0.2)) 

# OUTPUT
st.subheader('Your Report:') 

if user_result[0] == 0:
    st.success('You are not Diabetic') 
else:
    st.error('You are Diabetic') 

st.subheader('Model Accuracy:')

accuracy = accuracy_score(y_test, rf.predict(x_test)) * 100 
st.write(f"{accuracy:.2f}%")