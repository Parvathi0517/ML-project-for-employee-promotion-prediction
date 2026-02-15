import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder

# 🎨 Page setup
st.set_page_config(page_title="Employee Promotion Predictor", page_icon="🎓", layout="centered")

# 🏷️ Title
st.title("🎓 Employee Promotion Prediction App")
st.write("This app predicts whether an employee is **likely to be promoted** based on their details.")

# 📂 Load dataset
data = pd.read_csv("employee_data.csv")

# Show dataset preview
st.subheader("📊 Sample of the Data:")
st.dataframe(data.head())

# 🎯 Encode text columns
le = LabelEncoder()
for col in ['dept', 'education', 'gender']:
    data[col] = le.fit_transform(data[col])

# Split data into features (X) and target (y)
X = data.drop("promoted", axis=1)
y = data["promoted"]

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 🧠 Train the Decision Tree model
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# Model accuracy
accuracy = model.score(X_test, y_test)
st.success(f"✅ Model trained successfully with {accuracy*100:.2f}% accuracy!")

# 🧾 Input Section
st.markdown("### ✍️ Enter Employee Details")

col1, col2 = st.columns(2)
user_input = {}

for i, column in enumerate(X.columns):
    with (col1 if i % 2 == 0 else col2):
        user_input[column] = st.number_input(f"{column}", step=1.0)

# 🔮 Predict Button
if st.button("🔍 Predict Promotion"):
    user_data = pd.DataFrame([user_input])
    prediction = model.predict(user_data)
    
    st.markdown("---")
    if prediction[0] == 1:
        st.success("🎉 The Employee is **LIKELY TO BE PROMOTED!** 🏆")
        st.balloons()
    else:
        st.error("❌ The Employee is **NOT LIKELY TO BE PROMOTED.** 💼")

# 💡 Footer
st.markdown("<hr>", unsafe_allow_html=True)
st.caption("Developed by Niteshree Mahesh Koneri 💻 | Made with ❤️ using Streamlit")
