from fastapi import FastAPI, Request, UploadFile, File
from fastapi.responses import HTMLResponse
from fastapi.responses import FileResponse
from reportlab.pdfgen import canvas
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv
import pandas as pd
import os

# Load environment variables
load_dotenv()

# Get OpenAI key
api_key = os.getenv("OPENAI_API_KEY")

print("API Key Found:", api_key is not None)

# Create OpenAI client
client = OpenAI(api_key=api_key)

# FastAPI app
app = FastAPI()

# Templates folder
templates = Jinja2Templates(directory="templates")

# Conversation memory
conversation_history = []

# Uploaded dataframe
uploaded_df = None
latest_uploaded_file = None

latest_analysis = ""

@app.on_event("startup")
def reload_last_dataset():

    global uploaded_df
    global latest_uploaded_file
    latest_analysis = ""

    try:

        files = os.listdir("uploads")

        if len(files) > 0:

            latest_uploaded_file = (
                "uploads/" + files[-1]
            )

            if latest_uploaded_file.endswith(".csv"):

                uploaded_df = pd.read_csv(
                    latest_uploaded_file
                )

            elif latest_uploaded_file.endswith(".xlsx"):

                uploaded_df = pd.read_excel(
                    latest_uploaded_file
                )

            print(
                "Restored dataset:",
                latest_uploaded_file
            )

    except Exception as e:

        print(
            "No dataset restored:",
            e
        )


class ChatRequest(BaseModel):
    message: str


# ------------------------
# Website
# ------------------------

@app.get("/", response_class=HTMLResponse)
def website(request: Request):

    return templates.TemplateResponse(
        request=request,
        name="index.html"
    )


# ------------------------
# Chat Endpoint
# ------------------------

@app.post("/chat")
def chat(request: ChatRequest):

    global uploaded_df

    conversation_history.append(
        {
            "role": "user",
            "content": request.message
        }
    )

    messages = [
        {
            "role": "system",
            "content": """
You are a Senior Data Analyst.

Help with:
- Power BI
- SQL
- DAX
- Analytics
- Dashboard Design
- Interview Preparation

Use plain English.
Be concise.
Avoid markdown.
"""
        }
    ]

    if uploaded_df is not None:

        data_preview = (
            uploaded_df
            .head(10)
            .to_string(index=False)
        )

        messages.append(
            {
                "role": "system",
                "content": f"""
The user has uploaded a dataset.

Columns:
{list(uploaded_df.columns)}

Preview:

{data_preview}

You may answer questions about this dataset.
"""
            }
        )

    messages.extend(
        conversation_history[-10:]
    )

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages
    )

    ai_response = (
        response
        .choices[0]
        .message
        .content
    )

    conversation_history.append(
        {
            "role": "assistant",
            "content": ai_response
        }
    )

    return {
        "response": ai_response
    }


# ------------------------
# Upload CSV
# ------------------------

@app.post("/upload-csv")
def upload_csv(
    file: UploadFile = File(...)
):

    global uploaded_df
    global latest_uploaded_file

    file_path = (
        f"uploads/{file.filename}"
    )

    os.makedirs(
        "uploads",
        exist_ok=True
    )

    with open(
    file_path,
    "wb"
) as buffer:

        buffer.write(
        file.file.read()
    )

    # CSV support

    if file.filename.lower().endswith(".csv"):

        uploaded_df = pd.read_csv(
            file_path
        )

    # Excel support

    elif file.filename.lower().endswith(".xlsx"):

        uploaded_df = pd.read_excel(
            file_path
        )

    else:

        return {
            "error":
            "Only CSV and XLSX files are supported."
        }

    return {
        "filename": file.filename,
        "rows": len(uploaded_df),
        "columns": list(uploaded_df.columns),
        "sample_data": (
            uploaded_df
            .head()
            .to_dict(
                orient="records"
            )
        )
    }


# ------------------------
# Analyze Dataset
# ------------------------

@app.post("/analyze-dataset")
def analyze_dataset():

    global uploaded_df

    if uploaded_df is None:

        return {
            "analysis":
            "No dataset has been uploaded."
        }

    row_count = len(
        uploaded_df
    )

    column_count = len(
        uploaded_df.columns
    )

    columns = list(
        uploaded_df.columns
    )

    numeric_summary = ""

    numeric_columns = (
        uploaded_df
        .select_dtypes(
            include="number"
        )
    )

    if not numeric_columns.empty:

        numeric_summary = (
            numeric_columns
            .describe()
            .to_string()
        )

    sample_rows = (
        uploaded_df
        .head(20)
        .to_string(index=False)
    )

    unique_values = {}

    for col in uploaded_df.columns:

        values = (
            uploaded_df[col]
            .dropna()
            .unique()
            .tolist()
        )

        if len(values) <= 10:

            unique_values[col] = values

        response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": """
You are a Senior Data Analyst.

Provide:

Dataset Summary
Key Findings
Suggested KPIs
Recommended Power BI Visuals
Business Insights

Use plain text.
No markdown.
No hashtags.
No asterisks.
Use numbered sections.
"""
            },
            {
                "role": "user",
                "content": f"""
Rows:
{row_count}

Columns:
{columns}

Unique Values:
{unique_values}

Numeric Summary:
{numeric_summary}

Sample Data:
{sample_rows}
"""
            }
        ]
    )

    global latest_analysis

    latest_analysis = (
        response
        .choices[0]
        .message
        .content
    )

    return {
        "analysis": latest_analysis
    }

# ------------------------
# Download Report
# ------------------------

@app.get("/download-report")
def download_report():

    global latest_analysis

    pdf_file = "analysis_report.pdf"

    c = canvas.Canvas(pdf_file)

    c.setTitle("AI Analysis Report")

    width, height = c._pagesize

    y = height - 50

    c.setFont("Helvetica-Bold", 16)

    c.drawString(
        50,
        y,
        "AI Analyst Assistant Report"
    )

    y -= 40

    c.setFont("Helvetica", 10)

    max_width = 90

    for paragraph in latest_analysis.split("\n"):

        words = paragraph.split()

        current_line = ""

        for word in words:

            test_line = (
                current_line + " " + word
            ).strip()

            if len(test_line) <= max_width:

                current_line = test_line

            else:

                c.drawString(
                    50,
                    y,
                    current_line
                )

                y -= 15

                current_line = word

                if y < 50:

                    c.showPage()

                    y = height - 50

                    c.setFont(
                        "Helvetica",
                        10
                    )

        if current_line:

            c.drawString(
                50,
                y,
                current_line
            )

            y -= 20

        if y < 50:

            c.showPage()

            y = height - 50

            c.setFont(
                "Helvetica",
                10
            )

    c.save()

    return FileResponse(
        pdf_file,
        filename="analysis_report.pdf",
        media_type="application/pdf"
    )