import streamlit as st
import numpy as np
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.utils import to_categorical

if "history" not in st.session_state:
    st.session_state.history = []

st.title("🎲 百家樂 LSTM AI 預測助手")

col1, col2, col3, col4 = st.columns(4)
if col1.button("莊"):
    st.session_state.history.append("莊")
if col2.button("閒"):
    st.session_state.history.append("閒")
if col3.button("和"):
    st.session_state.history.append("和")
if col4.button("清除紀錄 ❌"):
    st.session_state.history = []

st.subheader("📜 已開紀錄")
st.write(" → ".join(st.session_state.history) if st.session_state.history else "尚未有紀錄")

def train_and_predict(history, look_back=5):
    if len(history) <= look_back:
        return None, None

    encoder = LabelEncoder()
    encoded = encoder.fit_transform(history)

    X, y = [], []
    for i in range(len(encoded) - look_back):
        X.append(encoded[i:i+look_back])
        y.append(encoded[i+look_back])

    X = np.array(X)
    y = np.array(y)

    y = to_categorical(y, num_classes=len(encoder.classes_))
    X = X.reshape((X.shape[0], X.shape[1], 1))

    model = Sequential()
    model.add(LSTM(32, input_shape=(look_back, 1)))
    model.add(Dense(16, activation='relu'))
    model.add(Dense(len(encoder.classes_), activation='softmax'))
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

    model.fit(X, y, epochs=50, batch_size=8, verbose=0)

    test_seq = np.array(encoded[-look_back:]).reshape((1, look_back, 1))
    prediction = model.predict(test_seq)

    return prediction, encoder

if len(st.session_state.history) >= 6:
    pred, encoder = train_and_predict(st.session_state.history)
    if pred is not None:
        st.subheader("🔮 AI 預測 (LSTM)")
        for i, label in enumerate(encoder.classes_):
            st.write(f"{label}: {pred[0][i]:.2f}")
        st.success(f"👉 預測下一局最可能是：{encoder.inverse_transform([np.argmax(pred)])[0]}")
    else:
        st.info("紀錄太少，還無法預測 (至少 6 局以上)")
