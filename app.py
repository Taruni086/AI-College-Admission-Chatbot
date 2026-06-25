import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
data = pd.read_csv("data.csv")

questions = data["Question"]
answers = data["Answer"]

# Convert questions into numerical vectors
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(questions)

# Chatbot function
def chatbot_response(user_input):
    user_vec = vectorizer.transform([user_input])
    similarity = cosine_similarity(user_vec, X)

    score = similarity.max()
    index = similarity.argmax()

    if score < 0.2:
        return "Sorry, I don't have information about that. Please contact the admission office."

    return answers[index]

# Course recommendation function
def recommend_course(interests):
    interests = interests.lower()

    if "programming" in interests or "coding" in interests or "software" in interests:
        return "Recommended Course: B.Tech Computer Science Engineering"

    elif "electronics" in interests or "circuits" in interests:
        return "Recommended Course: B.Tech Electronics and Communication Engineering"

    elif "machines" in interests or "mechanical" in interests:
        return "Recommended Course: B.Tech Mechanical Engineering"

    elif "construction" in interests or "buildings" in interests:
        return "Recommended Course: B.Tech Civil Engineering"

    elif "data" in interests or "ai" in interests or "machine learning" in interests:
        return "Recommended Course: B.Tech Artificial Intelligence / Data Science"

    else:
        return "Please enter your interests like programming, electronics, machines, construction, or AI."

# Streamlit UI
st.set_page_config(page_title="College Admission Chatbot", page_icon="🎓")

st.title("🎓 AI Chatbot for College Admissions")
st.write("Ask admission-related questions or enter your interests for course recommendation.")

menu = st.sidebar.selectbox(
    "Choose Option",
    ["Admission FAQ Chatbot", "Course Recommendation"]
)

if menu == "Admission FAQ Chatbot":
    st.subheader("Admission FAQ Chatbot")

    user_input = st.text_input("Ask your question:")

    if user_input:
        response = chatbot_response(user_input)
        st.success(response)

elif menu == "Course Recommendation":
    st.subheader("Course Recommendation")

    interests = st.text_input("Enter your interests:")

    if interests:
        course = recommend_course(interests)
        st.info(course)       