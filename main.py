from urllib import response

from fastapi import FastAPI, Request, UploadFile, File
from docx import Document
from pypdf import PdfReader
from fastapi.responses import HTMLResponse
from fastapi.responses import FileResponse
from reportlab.pdfgen import canvas
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
latest_resume_analysis = ""
latest_job_match_analysis = ""
latest_tailoring_analysis = ""
latest_interview_prep = ""

uploaded_resume_text = ""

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
# Upload Resume
# ------------------------

@app.post("/upload-resume")
def upload_resume(
    file: UploadFile = File(...)
):

    global uploaded_resume_text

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

    if file.filename.lower().endswith(".docx"):

        doc = Document(
            file_path
        )

        uploaded_resume_text = "\n".join(
            paragraph.text
            for paragraph
            in doc.paragraphs
        )

    elif file.filename.lower().endswith(".pdf"):

        reader = PdfReader(
            file_path
        )

        uploaded_resume_text = ""

        for page in reader.pages:

            uploaded_resume_text += (
                page.extract_text()
                + "\n"
            )

    else:

        return {
            "error":
            "Only DOCX and PDF files are supported."
        }

    return {
        "message":
        f"✅ Resume Loaded: {file.filename}"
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
# Generate DAX
# ------------------------

@app.post("/generate-dax")
def generate_dax(request: dict):

    dax_request = request.get("request", "")

    global uploaded_df

    columns = []

    if uploaded_df is not None:
        columns = uploaded_df.columns.tolist()
        table_name = "uploaded_dataset"

    print(columns)    

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": """
You are a Power BI DAX expert.

Return EXACTLY:

Measure Name:

<measure name>

DAX Formula:

<properly formatted DAX code>

Explanation:

<business explanation>

Format the DAX code across multiple lines.
Use indentation.
Use plain text.
No markdown.
"""
            },
            {
                "role": "user",
                "content": f"""
Business Request:

{dax_request}

Table Name:

{table_name}

Available Columns:

{columns}

IMPORTANT:

Use the table name exactly as provided.

Use ONLY column names from the Available Columns list.

DO NOT invent columns.

DO NOT invent table names.

If the requested measure cannot be created using the Available Columns, explain why.
"""
            }
        ]
    )

    return {
        "dax":
        response
        .choices[0]
        .message
        .content
    }

# ------------------------
# Generate SQL
# ------------------------

@app.post("/generate-sql")
def generate_sql(request: dict):

    sql_request = request.get("request", "")

    global uploaded_df

    columns = []

    if uploaded_df is not None:
        columns = uploaded_df.columns.tolist()

    table_name = "uploaded_dataset"

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": """
You are an expert SQL developer.

Return EXACTLY:

Query Name:

<query name>

SQL Query:

<formatted SQL>

Explanation:

<business explanation>

Use plain text.
Format SQL across multiple lines.
Use indentation.
No markdown.

Always use the provided table name.
Always use the provided columns.
Never invent schema elements.
"""
            },
            {
    "role": "user",
    "content": f"""
Business Request:

{sql_request}

Table Name:

{table_name}

Available Columns:

{columns}

IMPORTANT:

Use the table name exactly as provided.

Use ONLY column names from the Available Columns list.

DO NOT invent columns.

DO NOT invent table names.

If the query cannot be created using the available columns, explain why.
"""
}
        ]
    )

    return {
        "sql":
        response
        .choices[0]
        .message
        .content
    }

# ------------------------
# Generate BI Package
# ------------------------

@app.post("/generate-bi-package")
def generate_bi_package(request: dict):

    global uploaded_df

    package_request = request.get("request", "")

    columns = []

    if uploaded_df is not None:
        columns = uploaded_df.columns.tolist()

    table_name = "uploaded_dataset"

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": """
You are a Senior Business Intelligence Consultant.

Return the BI Package using clearly separated sections.

Insert a blank line between each section.

Make the output easy to copy into Power BI project documentation.
"""
            },
            {
                "role": "user",
                "content": f"""
Business Problem:

{package_request}

Table Name:

{table_name}

Available Columns:

{columns}

IMPORTANT:

Use the table name exactly as provided.

Use ONLY column names from the Available Columns list.

DO NOT invent columns.

DO NOT invent table names.
"""
            }
        ]
    )

    return {
        "bi_package":
        response
        .choices[0]
        .message
        .content
    }

# ------------------------
# Generate Power BI Build Guide
# ------------------------

@app.post("/generate-build-guide")
def generate_build_guide(request: dict):

    global uploaded_df

    build_request = request.get("request", "")

    columns = []

    if uploaded_df is not None:
        columns = uploaded_df.columns.tolist()

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": """
You are a Senior Power BI Consultant.

Create:

1. Suggested KPIs
2. Suggested DAX Measures
3. Recommended Visuals
4. Recommended Slicers
5. Dashboard Layout

Format the response for a Power BI developer.

Use plain text.
No markdown.
No hashtags.
"""
            },
            {
                "role": "user",
                "content": f"""
Dashboard Request:

{build_request}

Available Columns:

{columns}

Use only available columns.
"""
            }
        ]
    )

    return {
        "build_guide":
        response
        .choices[0]
        .message
        .content
    }

# ------------------------
# Analyze Resume
# ------------------------

@app.post("/analyze-resume")
def analyze_resume(request: dict):

    role = request.get("role", "")

    global uploaded_resume_text
    global latest_resume_analysis

    if uploaded_resume_text == "":
        return {
            "analysis":
            "No resume has been uploaded."
        }

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": """
You are an expert recruiter, hiring manager, and ATS consultant.

Create:

1. ATS Match Score (0-100)
2. Resume Match Score (0-100)
3. Resume Strengths
4. Resume Weaknesses
5. Missing Keywords
6. Recommended Skills
7. Suggested Improvements
8. Interview Readiness Assessment

Return realistic scores.

Explain the reasoning behind each score.

Use plain text.

Display ATS Match Score and Resume Match Score at the very top of the response.

Place each score on its own line.

Insert a blank line before continuing with other sections.

No markdown.
"""
            },
            {
    "role": "user",
    "content": f"""
Target Role:

{role}

Resume Content:

{uploaded_resume_text}

Analyze this resume against the target role.
"""
}
        ]
    )

    latest_resume_analysis = (
        response
        .choices[0]
        .message
        .content
    )

    return {
        "analysis":
        latest_resume_analysis
    }

# ------------------------
# Generate Dashboard
# ------------------------

@app.post("/generate-dashboard")
def generate_dashboard():

    global uploaded_df

    if uploaded_df is None:

        return {
            "dashboard":
            "No dataset uploaded."
        }

    data_preview = (
        uploaded_df
        .head(20)
        .to_string(index=False)
    )

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": """
You are a Senior Power BI Consultant.

Create:

1. Dashboard Name
2. KPI Recommendations
3. Visual Recommendations
4. Filters
5. Suggested Layout
6. Dashboard Wireframe

IMPORTANT:

Create a simple dashboard wireframe using text.

Example:

[ Total Revenue ] [ Avg Revenue ] [ Growth Rate ]

-----------------------------------------

Revenue Trend Chart

-----------------------------------------

Revenue by Product | Revenue Share

-----------------------------------------

Filters
Date | Product

IMPORTANT:

- Do not use markdown.
- Do not use # symbols.
- Do not use * symbols.
- Use plain text only.
- Use numbered sections.
- Format the response for a business audience.
"""
            },
            {
                "role": "user",
                "content": f"""
Columns:
{list(uploaded_df.columns)}

Dataset Preview:

{data_preview}
"""
            }
        ]
    )

    return {
        "dashboard":
        response.choices[0].message.content
    }

# ------------------------
# Create Revenue Chart
# ------------------------

def create_revenue_chart():

    global uploaded_df

    if uploaded_df is None:
        return None

    numeric_columns = uploaded_df.select_dtypes(
        include="number"
    )

    if numeric_columns.empty:
        return None

    revenue_column = numeric_columns.columns[0]

    plt.figure(
        figsize=(6, 4)
    )

    plt.plot(
        uploaded_df[revenue_column],
        marker="o"
    )

    plt.title(
        "Revenue Trend"
    )

    plt.ylabel(
        revenue_column
    )

    plt.tight_layout()

    chart_file = "revenue_chart.png"

    plt.savefig(
        chart_file
    )

    plt.close()

    return chart_file

# ------------------------
# Create Product Chart
# ------------------------

def create_product_chart():

    global uploaded_df

    if uploaded_df is None:
        return None

    if "Product" not in uploaded_df.columns:
        return None

    numeric_columns = uploaded_df.select_dtypes(
        include="number"
    )

    if numeric_columns.empty:
        return None

    revenue_column = numeric_columns.columns[0]

    product_totals = (
        uploaded_df
        .groupby("Product")[revenue_column]
        .sum()
    )

    plt.figure(
        figsize=(6, 4)
    )

    product_totals.plot(
        kind="bar"
    )

    plt.title(
        "Revenue by Product"
    )

    plt.ylabel(
        revenue_column
    )

    plt.tight_layout()

    chart_file = "product_chart.png"

    plt.savefig(
        chart_file
    )

    plt.close()

    return chart_file

# ------------------------
# Create Dashboard Mockup
# ------------------------

def create_dashboard_mockup():

    image = Image.new(
        "RGB",
        (1000, 700),
        color="white"
    )

    draw = ImageDraw.Draw(image)

    draw.rectangle(
        [50, 50, 950, 120],
        outline="black",
        width=3
    )

    draw.text(
        (350, 70),
        "Executive Dashboard",
        fill="black"
    )

    draw.rectangle(
        [50, 150, 300, 250],
        outline="blue",
        width=3
    )

    draw.text(
        (90, 190),
        "Total Revenue KPI",
        fill="black"
    )

    draw.rectangle(
        [375, 150, 625, 250],
        outline="blue",
        width=3
    )

    draw.text(
        (420, 190),
        "Average Revenue",
        fill="black"
    )

    draw.rectangle(
        [700, 150, 950, 250],
        outline="blue",
        width=3
    )

    draw.text(
        (760, 190),
        "Growth Rate",
        fill="black"
    )

    draw.rectangle(
        [50, 300, 950, 450],
        outline="green",
        width=3
    )

    draw.text(
        (400, 360),
        "Revenue Trend",
        fill="black"
    )

    draw.rectangle(
        [50, 500, 475, 650],
        outline="purple",
        width=3
    )

    draw.text(
        (170, 570),
        "Revenue by Product",
        fill="black"
    )

    draw.rectangle(
        [525, 500, 950, 650],
        outline="orange",
        width=3
    )

    draw.text(
        (690, 570),
        "Revenue Share",
        fill="black"
    )

    image.save(
        "dashboard_mockup.png"
    )

    return "dashboard_mockup.png"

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

    chart_file = create_revenue_chart()
    product_chart = create_product_chart()

    if chart_file:

        c.drawImage(
            chart_file,
            50,
            y - 200,
            width=400,
            height=200
        )

        y -= 250

    if product_chart:

        c.drawImage(
            product_chart,
            50,
            y - 200,
            width=400,
            height=200
        )

        y -= 230

    c.setFont(
        "Helvetica",
        10
    )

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

# ------------------------
# Download Resume Review
# ------------------------

@app.get("/download-resume-review")
def download_resume_review():

    global latest_resume_analysis

    pdf_file = "resume_review.pdf"

    c = canvas.Canvas(pdf_file)

    c.setTitle("Resume Review")

    width, height = c._pagesize

    y = height - 50

    c.setFont(
        "Helvetica-Bold",
        16
    )

    c.drawString(
        50,
        y,
        "Resume Analysis Report"
    )

    y -= 40

    c.setFont(
        "Helvetica",
        10
    )

    max_width = 90

    for paragraph in latest_resume_analysis.split("\n"):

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
        filename="resume_review.pdf",
        media_type="application/pdf"
    )

# ------------------------
# Download Job Match Report
# ------------------------

@app.get("/download-job-match")
def download_job_match():

    global latest_job_match_analysis

    pdf_file = "job_match_report.pdf"

    c = canvas.Canvas(pdf_file)

    c.setTitle(
        "Resume Job Match Report"
    )

    width, height = c._pagesize

    y = height - 50

    c.setFont(
        "Helvetica-Bold",
        16
    )

    c.drawString(
        50,
        y,
        "Resume vs Job Description Report"
    )

    y -= 40

    c.setFont(
        "Helvetica",
        10
    )

    max_width = 90

    for paragraph in (
        latest_job_match_analysis
        .split("\n")
    ):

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
        filename="job_match_report.pdf",
        media_type="application/pdf"
    )

# ------------------------
# Download Tailoring Report
# ------------------------

@app.get("/download-tailoring-report")
def download_tailoring_report():

    global latest_tailoring_analysis

    pdf_file = "tailoring_report.pdf"

    c = canvas.Canvas(pdf_file)

    c.setTitle(
        "Resume Tailoring Report"
    )

    width, height = c._pagesize

    y = height - 50

    c.setFont(
        "Helvetica-Bold",
        16
    )

    c.drawString(
        50,
        y,
        "Resume Tailoring Report"
    )

    y -= 40

    c.setFont(
        "Helvetica",
        10
    )

    max_width = 90

    for paragraph in (
        latest_tailoring_analysis
        .split("\n")
    ):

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
        filename="tailoring_report.pdf",
        media_type="application/pdf"
    )

# ------------------------
# Download Interview Prep
# ------------------------

@app.get("/download-interview-prep")
def download_interview_prep():

    global latest_interview_prep

    pdf_file = "interview_prep_report.pdf"

    c = canvas.Canvas(pdf_file)

    c.setTitle(
        "Interview Preparation Report"
    )

    width, height = c._pagesize

    y = height - 50

    c.setFont(
        "Helvetica-Bold",
        16
    )

    c.drawString(
        50,
        y,
        "Interview Preparation Report"
    )

    y -= 40

    c.setFont(
        "Helvetica",
        10
    )

    max_width = 90

    for paragraph in (
        latest_interview_prep
        .split("\n")
    ):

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
        filename="interview_prep_report.pdf",
        media_type="application/pdf"
    )

# ------------------------
# Interview Prep Generator
# ------------------------

@app.post("/interview-prep")
def interview_prep(request: dict):

    global uploaded_resume_text

    if uploaded_resume_text == "":
        return {
            "analysis":
            "No resume has been uploaded."
        }

    job_description = request.get(
        "job_description",
        ""
    )

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": """
You are an expert recruiter,
hiring manager, and interview coach.

Create:

1. Top 10 Likely Interview Questions

2. Suggested Answers

3. Behavioral Questions

4. Technical Questions

5. Questions To Ask The Interviewer

6. Resume Highlights To Emphasize

Use plain text.

No markdown.
"""
            },
            {
                "role": "user",
                "content": f"""
Resume:

{uploaded_resume_text}

Job Description:

{job_description}
"""
            }
        ]
    )

    global latest_interview_prep

    latest_interview_prep = (
        response
        .choices[0]
        .message
        .content
    )

    return {
        "analysis":
        latest_interview_prep
    }

# ------------------------
# Resume Bullet Rewriter
# ------------------------

@app.post("/rewrite-resume-bullet")
def rewrite_resume_bullet(request: dict):

    bullet = request.get(
        "bullet",
        ""
    )

    role = request.get(
        "role",
        ""
    )

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": """
You are an expert recruiter and resume writer.

Rewrite resume bullets to:

- Sound professional
- Highlight business impact
- Use strong action verbs
- Quantify achievements when possible
- Align to the target role

Return:

Original Bullet

Improved Resume Bullet

Why It Is Better

Use plain text.
No markdown.
"""
            },
            {
                "role": "user",
                "content": f"""
Target Role:

{role}

Resume Bullet:

{bullet}
"""
            }
        ]
    )

    return {
        "rewrite":
        response
        .choices[0]
        .message
        .content
    }

# ------------------------
# Resume vs Job Description
# ------------------------

@app.post("/match-job-description")
def match_job_description(request: dict):

    global uploaded_resume_text

    if uploaded_resume_text == "":
        return {
            "analysis":
            "No resume has been uploaded."
        }

    job_description = request.get(
        "job_description",
        ""
    )

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": """
You are an expert recruiter and ATS consultant.

Create:

1. Overall Match Score (0-100)
2. Strong Matches
3. Missing Skills
4. Missing Keywords
5. Recommended Resume Changes
6. Recommended Resume Bullet Improvements

Use plain text.

Display Overall Match Score first.

No markdown.
"""
            },
            {
                "role": "user",
                "content": f"""
Resume:

{uploaded_resume_text}

Job Description:

{job_description}
"""
            }
        ]
    )

    global latest_job_match_analysis

    latest_job_match_analysis = (
        response
        .choices[0]
        .message
        .content
    )

    return {
        "analysis":
        latest_job_match_analysis
    }

# ------------------------
# Resume Tailoring Generator
# ------------------------

@app.post("/resume-tailoring")
def resume_tailoring(request: dict):

    global uploaded_resume_text

    if uploaded_resume_text == "":
        return {
            "analysis":
            "No resume has been uploaded."
        }

    job_description = request.get(
        "job_description",
        ""
    )

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": """
You are an expert recruiter,
career coach, and ATS consultant.

Create:

1. Tailored Professional Summary

2. Skills To Highlight

3. Keywords To Add

4. Most Relevant Experience

5. Resume Sections To Improve

6. Top 5 Changes To Make Before Applying

Use plain text.

No markdown.
"""
            },
            {
                "role": "user",
                "content": f"""
Resume:

{uploaded_resume_text}

Job Description:

{job_description}
"""
            }
        ]
    )

    global latest_tailoring_analysis

    latest_tailoring_analysis = (
        response
        .choices[0]
        .message
        .content
    )

    return {
        "analysis":
        latest_tailoring_analysis
    }   

# ------------------------
# Dashboard Mockup Route
# ------------------------

@app.get("/dashboard-mockup")
def dashboard_mockup():

    image_file = (
        create_dashboard_mockup()
    )

    return FileResponse(
        image_file,
        media_type="image/png",
        filename="dashboard_mockup.png"
    )