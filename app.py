import joblib
import streamlit as st

# Load model and vectorizer
model = joblib.load('outputs/spam_model.pkl')
vectorizer = joblib.load('outputs/vectorizer.pkl')

st.title('📩 Spam Message Detection App')
st.write(
    'Enter a message below to check whether it is **Spam** or **Ham (Legit)**.'
)

# Text input
user_input = st.text_area('Message Text:', '')

if st.button('Predict'):
  if user_input.strip() != '':
    # Vectorize input
    input_vector = vectorizer.transform([user_input])
    prediction = model.predict(input_vector)[0]

    if prediction == 'spam':
      st.error('🚨 Warning! This message is classified as **SPAM**.')
    else:
      st.success('✅ Safe! This message is classified as **HAM (Legit)**.')
  else:
    st.warning('Please enter a valid message!')