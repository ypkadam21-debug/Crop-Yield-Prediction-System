import pickle
import numpy as np
import pandas as pd
import gradio as gr

dtr = pickle.load(open('dtr.pkl', 'rb'))
preprocessor = pickle.load(open('preprocessor.pkl', 'rb'))
df = pd.read_csv('yield_df.csv.csv')

def prediction(Year, rain, pesticides, temp, Area, Item):
    features = np.array([[Year, rain, pesticides, temp, Area, Item]], dtype=object)
    transformed = preprocessor.transform(features)
    result = dtr.predict(transformed).reshape(1, -1)[0][0]
    return f"{result:,.2f} hg/ha"

demo = gr.Interface(
    fn=prediction,
    inputs=[
        gr.Number(label="Year", value=2013),
        gr.Number(label="Average rainfall (mm/year)", value=1485.0),
        gr.Number(label="Pesticides (tonnes)", value=121.0),
        gr.Number(label="Average temperature (°C)", value=16.37),
        gr.Dropdown(sorted(df['Area'].unique().tolist()), label="Country / Area"),
        gr.Dropdown(sorted(df['Item'].unique().tolist()), label="Crop"),
    ],
    outputs=gr.Textbox(label="Predicted yield"),
    title="🌾 Crop Yield Prediction",
    description="Enter the details and click Submit.",
)

demo.launch()