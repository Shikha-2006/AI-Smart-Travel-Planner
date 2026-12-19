import os
import re
import json
import html
from io import BytesIO

import requests
import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle,
    PageBreak, KeepTogether
)

# ---------------------------------------------------------
# 1. APP CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="AI Smart Travel Planner",
    page_icon="✈️",
    layout="wide"
)

load_dotenv()


def get_api_key(key_name):
    """Read secrets from Streamlit Cloud first, then local .env."""
    try:
        value = st.secrets.get(key_name, "")
        if value:
            return value
    except Exception:
        pass
    return os.getenv(key_name, "")


GOOGLE_API_KEY = get_api_key("GOOGLE_API_KEY")
UNSPLASH_API_KEY = get_api_key("UNSPLASH_API_KEY")
OPENWEATHER_API_KEY = get_api_key("OPENWEATHER_API_KEY")


# ---------------------------------------------------------
# 2. CUSTOM DESIGN
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    :root {
        --ink: #173b36;
        --muted: #687873;
        --accent: #0b4942;
        --line: #d9e0d9;
        --paper: #f5f7f2;
        --soft: #eaf0eb;
        --rust: #a34f32;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background: var(--paper);
        color: var(--ink);
    }

    .block-container {
        max-width: 1180px;
        padding-top: 1.2rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3, h4 {
        color: var(--ink) !important;
        letter-spacing: -.4px;
    }

    .hero-brand {
        color: var(--rust);
        font-size: 19px;
        font-weight: 800;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 12px;
    }

    .hero-title {
        color: var(--ink);
        font-size: clamp(30px, 4vw, 44px);
        font-weight: 800;
        line-height: 1.12;
        margin-bottom: 10px;
    }

    .hero-subtitle {
        color: var(--muted);
        font-size: 16px;
        line-height: 1.6;
        margin-bottom: 25px;
    }

    .section-title {
        color: var(--ink);
        font-size: 18px;
        font-weight: 800;
        margin-bottom: 12px;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        border: 1px solid var(--line);
        border-radius: 15px;
        background: rgba(255,255,255,.55);
    }

    div[data-testid="stTextInput"] input,
    div[data-testid="stNumberInput"] input {
        background: var(--soft);
        border: 1px solid #cbd6ce;
        border-radius: 9px;
        color: var(--ink);
    }

    div.stButton > button,
    div.stDownloadButton > button {
        background: var(--accent);
        color: white;
        border: 0;
        border-radius: 28px;
        min-height: 46px;
        font-weight: 700;
    }

    div.stButton > button:hover,
    div.stDownloadButton > button:hover {
        background: #12645a;
        color: white;
        border: 0;
    }

    .summary-line {
        display: flex;
        justify-content: space-between;
        gap: 12px;
        padding: 10px 0;
        border-bottom: 1px solid #e1e7e0;
        color: var(--muted);
        font-size: 13px;
    }

    .summary-line strong {
        color: var(--ink);
        text-align: right;
    }

    .summary-note {
        background: #f8eee8;
        border-radius: 10px;
        padding: 12px;
        color: #7b4937;
        font-size: 12px;
        line-height: 1.55;
        margin: 14px 0;
    }

    @media (max-width: 700px) {
        .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True
)



# Main application heading
st.title("✈️ AI SMART TRAVEL PLANNER")
st.markdown(
    """
    <div class="hero-title">Plan your dream trip in minutes</div>
    <div class="hero-subtitle">
        Tell us what you love. Your AI travel assistant will build a
        day-by-day plan around your budget and travel style.
    </div>
    """,
    unsafe_allow_html=True
)

# ---------------------------------------------------------
# 3. GEMINI MODEL
# ---------------------------------------------------------
@st.cache_resource
def load_ai_model(api_key):
    if not api_key:
        return None

    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=api_key,
        temperature=0.45
    )


def extract_json_response(response):
    """Extract a JSON object from Gemini's response safely."""
    content = response.content if hasattr(response, "content") else response

    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text", "")))
            else:
                parts.append(str(item))
        content = "".join(parts)

    text = str(content).strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)

    start = text.find("{")
    if start == -1:
        raise ValueError("Gemini response mein JSON object nahi mila.")

    # raw_decode handles nested objects without relying on the last brace.
    decoder = json.JSONDecoder()
    data, _ = decoder.raw_decode(text[start:])

    if not isinstance(data, dict):
        raise ValueError("Gemini response ka JSON object valid nahi hai.")

    return data


# ---------------------------------------------------------
# 4. OPTIONAL API HELPERS
# ---------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def get_place_image(place, destination):
    """Return an Unsplash image URL, or None if unavailable."""
    if not UNSPLASH_API_KEY:
        return None

    try:
        response = requests.get(
            "https://api.unsplash.com/search/photos",
            params={
                "query": f"{place} {destination} travel",
                "per_page": 8,
                "orientation": "landscape",
                "content_filter": "high",
                "client_id": UNSPLASH_API_KEY
            },
            timeout=15
        )
        response.raise_for_status()
        results = response.json().get("results", [])

        if not results:
            return None

        terms = [
            word.lower()
            for word in f"{place} {destination}".split()
            if len(word) > 2
        ]

        ranked = sorted(
            results,
            key=lambda item: sum(
                term in (
                    (item.get("alt_description") or "") + " " +
                    (item.get("description") or "")
                ).lower()
                for term in terms
            ),
            reverse=True
        )

        return ranked[0].get("urls", {}).get("regular")

    except requests.RequestException:
        return None
    except (ValueError, KeyError, TypeError):
        return None


@st.cache_data(ttl=1800, show_spinner=False)
def get_weather(destination):
    if not OPENWEATHER_API_KEY:
        return None

    try:
        response = requests.get(
            "https://api.openweathermap.org/data/2.5/weather",
            params={
                "q": destination,
                "appid": OPENWEATHER_API_KEY,
                "units": "metric"
            },
            timeout=12
        )
        response.raise_for_status()
        data = response.json()

        return {
            "temperature": round(data["main"]["temp"], 1),
            "feels_like": round(data["main"]["feels_like"], 1),
            "humidity": data["main"]["humidity"],
            "description": data["weather"][0]["description"].title()
        }

    except (requests.RequestException, KeyError, IndexError, ValueError):
        return None


# ---------------------------------------------------------
# 5. NORMALIZE AI DATA
# ---------------------------------------------------------
def normalize_trip_data(data, days, budget):
    defaults = {
        "overview": "Your personalized trip plan is ready.",
        "attractions": [],
        "hotels": [],
        "itinerary": [],
        "food": [],
        "budget_breakdown": {},
        "tips": [],
        "packing_checklist": []
    }

    for key, default in defaults.items():
        if key not in data or data[key] is None:
            data[key] = default

    list_keys = [
        "attractions", "hotels", "itinerary",
        "food", "tips", "packing_checklist"
    ]

    for key in list_keys:
        if not isinstance(data[key], list):
            data[key] = []

    if not isinstance(data["budget_breakdown"], dict):
        data["budget_breakdown"] = {}

    # Keep only valid itinerary day objects and ensure exactly requested days.
    day_map = {}
    for item in data["itinerary"]:
        if isinstance(item, dict):
            try:
                day_number = int(item.get("day", 0))
                if 1 <= day_number <= int(days):
                    day_map[day_number] = item
            except (TypeError, ValueError):
                continue

    normalized_itinerary = []
    for day_number in range(1, int(days) + 1):
        normalized_itinerary.append(
            day_map.get(
                day_number,
                {
                    "day": day_number,
                    "title": f"Explore day {day_number}",
                    "activities": [
                        "Explore a popular local attraction.",
                        "Enjoy local food.",
                        "Keep time for rest and local travel."
                    ]
                }
            )
        )

    data["itinerary"] = normalized_itinerary

    clean_budget = {}
    for key, value in data["budget_breakdown"].items():
        try:
            amount = float(value)
            if amount >= 0:
                clean_budget[str(key)] = amount
        except (TypeError, ValueError):
            continue

    if not clean_budget:
        clean_budget = {
            "Transport": budget * 0.25,
            "Hotel": budget * 0.35,
            "Food": budget * 0.20,
            "Activities": budget * 0.12,
            "Miscellaneous": budget * 0.08
        }

    data["budget_breakdown"] = clean_budget

    # Keep text fields safe and predictable for display/PDF.
    for key in ["overview"]:
        data[key] = str(data.get(key, defaults[key]))

    return data


# ---------------------------------------------------------
# 6. GENERATE TRAVEL PLAN
# ---------------------------------------------------------
def generate_trip_plan(
    destination, days, budget, travelers, travel_style,
    interests, transport, food_preference, season
):
    model = load_ai_model(GOOGLE_API_KEY)

    if model is None:
        raise ValueError(
            "GOOGLE_API_KEY missing hai. .env file ya Streamlit Secrets check karein."
        )

    interests_text = ", ".join(interests) if interests else "General sightseeing"

    prompt = f"""
You are an India-focused travel planner.
Return ONLY one valid JSON object. Do not use markdown fences.

Create a practical and personalized trip plan using these details:
Destination: {destination}
Duration: exactly {days} days
Total group budget: INR {budget}
Number of travellers: {travelers}
Travel type: {travel_style}
Interests: {interests_text}
Transport: {transport}
Food preference: {food_preference}
Season: {season}

Important rules:
- Make exactly {days} itinerary objects, one for each day.
- Every itinerary day must have a day number, title and 3 to 5 activities.
- Include 6 to 8 real, destination-relevant attractions.
- Include 3 stay suggestions. Do not claim live availability.
- Include 5 local food suggestions matching the food preference.
- Include 6 practical travel tips and 8 packing checklist items.
- Budget category values must be numbers in INR and add up close to {budget}.
- Treat prices as approximate estimates, not live quotes.
- Do not invent live weather, hotel availability, booking status or opening hours.
- If budget is too low, clearly explain this in the overview.

Return this exact JSON structure:
{{
  "overview": "3 to 5 sentence trip overview",
  "attractions": [
    {{"name": "Place name", "description": "Useful detail", "category": "Nature"}}
  ],
  "hotels": [
    {{"name": "Hotel or stay area", "type": "Budget", "estimated_price": "Approx INR per night", "reason": "Why it suits this group"}}
  ],
  "itinerary": [
    {{"day": 1, "title": "Day title", "activities": ["Activity 1", "Activity 2", "Activity 3"]}}
  ],
  "food": [
    {{"name": "Local dish", "description": "What it is and where/how to try it"}}
  ],
  "budget_breakdown": {{
    "Transport": 0,
    "Hotel": 0,
    "Food": 0,
    "Activities": 0,
    "Miscellaneous": 0
  }},
  "tips": ["Practical tip"],
  "packing_checklist": ["Packing item"]
}}
"""

    response = model.invoke(prompt)
    trip_data = extract_json_response(response)

    required_lists = [
        "attractions", "hotels", "itinerary",
        "food", "tips", "packing_checklist"
    ]

    missing = [
        key for key in required_lists
        if not isinstance(trip_data.get(key), list) or not trip_data.get(key)
    ]

    if (
        not trip_data.get("overview") or
        not isinstance(trip_data.get("budget_breakdown"), dict) or
        not trip_data.get("budget_breakdown")
    ):
        missing.append("overview_or_budget")

    if missing:
        repair_prompt = f"""
Complete and correct this travel plan JSON.
Missing sections: {", ".join(missing)}
Return the FULL corrected JSON object only.
Keep useful existing content. Make exactly {days} itinerary days.
Keep the total budget close to INR {budget}.
Do not invent live availability or live weather.
Current JSON:
{json.dumps(trip_data, ensure_ascii=False)}
"""
        try:
            repaired = extract_json_response(model.invoke(repair_prompt))
            for key, value in repaired.items():
                if key not in trip_data or not trip_data.get(key):
                    trip_data[key] = value
        except Exception:
            # Continue with the first valid response; normalizer fills basic gaps.
            pass

    return normalize_trip_data(trip_data, days, budget)


# ---------------------------------------------------------
# 7. PDF HELPERS
# ---------------------------------------------------------
def safe_pdf_text(value):
    """Escape text before placing it inside a ReportLab Paragraph."""
    return html.escape(str(value)).replace("\n", "<br/>")


def download_image_bytes(image_url):
    if not image_url:
        return None

    try:
        response = requests.get(image_url, timeout=15)
        response.raise_for_status()

        content_type = response.headers.get("Content-Type", "")
        if not content_type.startswith("image/"):
            return None

        return BytesIO(response.content)

    except requests.RequestException:
        return None


def build_travel_pdf(data, destination, trip_inputs, hero_image_url):
    """Create a readable PDF containing the plan and available place images."""
    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=17 * mm,
        leftMargin=17 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"AI Travel Plan - {destination}",
        author="AI Smart Travel Planner"
    )

    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name="MainTitleCustom",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=21,
        leading=26,
        textColor=colors.HexColor("#173b36"),
        alignment=TA_CENTER,
        spaceAfter=8
    ))

    styles.add(ParagraphStyle(
        name="SubTitleCustom",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=15,
        textColor=colors.HexColor("#687873"),
        alignment=TA_CENTER,
        spaceAfter=14
    ))

    styles.add(ParagraphStyle(
        name="SectionCustom",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=15,
        leading=19,
        textColor=colors.HexColor("#0b4942"),
        spaceBefore=13,
        spaceAfter=7
    ))

    styles.add(ParagraphStyle(
        name="BodyCustom",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=14,
        textColor=colors.HexColor("#263b36"),
        spaceAfter=5
    ))

    styles.add(ParagraphStyle(
        name="SmallCustom",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#687873"),
        spaceAfter=4
    ))

    story = []

    story.append(Paragraph("AI SMART TRAVEL PLANNER", styles["MainTitleCustom"]))
    story.append(Paragraph(
        f"Personalized travel guide for {safe_pdf_text(destination)}",
        styles["SubTitleCustom"]
    ))

    # Trip summary table
    summary_rows = [
        ["Destination", destination],
        ["Duration", f'{trip_inputs.get("days", "-")} days'],
        ["Travellers", str(trip_inputs.get("travelers", "-"))],
        ["Travel style", str(trip_inputs.get("style", "-"))],
        ["Total budget", f'INR {trip_inputs.get("budget", 0):,.0f}']
    ]

    summary_table = Table(summary_rows, colWidths=[42 * mm, 125 * mm])
    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eaf0eb")),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#173b36")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d9e0d9")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7)
    ]))
    story.append(summary_table)
    story.append(Spacer(1, 10))

    # Destination/hero image
    hero_bytes = download_image_bytes(hero_image_url)
    if hero_bytes:
        try:
            hero = Image(hero_bytes, width=170 * mm, height=75 * mm)
            hero.hAlign = "CENTER"
            story.append(hero)
            story.append(Paragraph(
                "Destination image (illustrative)",
                styles["SmallCustom"]
            ))
        except Exception:
            pass

    story.append(Paragraph("Trip overview", styles["SectionCustom"]))
    story.append(Paragraph(
        safe_pdf_text(data.get("overview", "")),
        styles["BodyCustom"]
    ))

    # Attractions with photos
    story.append(Paragraph("Places to explore", styles["SectionCustom"]))

    attractions = data.get("attractions", [])
    if not attractions:
        story.append(Paragraph("No attraction details were provided.", styles["BodyCustom"]))

    for place in attractions:
        if not isinstance(place, dict):
            continue

        name = place.get("name", "Suggested place")
        category = place.get("category", "Attraction")
        description = place.get("description", "")

        story.append(Paragraph(
            f"<b>{safe_pdf_text(name)}</b> "
            f"<font color='#a34f32'>({safe_pdf_text(category)})</font>",
            styles["BodyCustom"]
        ))
        story.append(Paragraph(safe_pdf_text(description), styles["BodyCustom"]))

        photo_url = get_place_image(str(name), destination)
        photo_bytes = download_image_bytes(photo_url)

        if photo_bytes:
            try:
                photo = Image(photo_bytes, width=115 * mm, height=53 * mm)
                photo.hAlign = "LEFT"
                story.append(photo)
                story.append(Spacer(1, 5))
            except Exception:
                pass

    # Stay recommendations
    story.append(Paragraph("Stay recommendations", styles["SectionCustom"]))
    for hotel in data.get("hotels", []):
        if not isinstance(hotel, dict):
            continue

        story.append(Paragraph(
            f"<b>{safe_pdf_text(hotel.get('name', 'Suggested stay'))}</b>",
            styles["BodyCustom"]
        ))
        story.append(Paragraph(
            f"Type: {safe_pdf_text(hotel.get('type', 'Not specified'))} | "
            f"Estimated price: {safe_pdf_text(hotel.get('estimated_price', 'Not specified'))}",
            styles["SmallCustom"]
        ))
        story.append(Paragraph(
            safe_pdf_text(hotel.get("reason", "")),
            styles["BodyCustom"]
        ))

    # Itinerary
    story.append(Paragraph("Day-by-day itinerary", styles["SectionCustom"]))
    for day in data.get("itinerary", []):
        if not isinstance(day, dict):
            continue

        story.append(Paragraph(
            f"<b>Day {safe_pdf_text(day.get('day', ''))}: "
            f"{safe_pdf_text(day.get('title', 'Explore'))}</b>",
            styles["BodyCustom"]
        ))

        activities = day.get("activities", [])
        for activity in activities:
            story.append(Paragraph(
                f"&bull; {safe_pdf_text(activity)}",
                styles["BodyCustom"]
            ))

    # Food
    story.append(Paragraph("Local food to try", styles["SectionCustom"]))
    for food in data.get("food", []):
        if not isinstance(food, dict):
            continue
        story.append(Paragraph(
            f"<b>{safe_pdf_text(food.get('name', 'Local dish'))}</b>",
            styles["BodyCustom"]
        ))
        story.append(Paragraph(
            safe_pdf_text(food.get("description", "")),
            styles["BodyCustom"]
        ))

    # Budget table
    story.append(Paragraph("Estimated budget breakdown", styles["SectionCustom"]))
    budget_rows = [["Category", "Estimated amount (INR)"]]
    total_estimate = 0

    for key, value in data.get("budget_breakdown", {}).items():
        try:
            amount = float(value)
        except (TypeError, ValueError):
            continue
        total_estimate += amount
        budget_rows.append([str(key).replace("_", " ").title(), f"{amount:,.0f}"])

    budget_rows.append(["Estimated total", f"{total_estimate:,.0f}"])

    budget_table = Table(budget_rows, colWidths=[95 * mm, 72 * mm])
    budget_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0b4942")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#eaf0eb")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d9e0d9")),
        ("ALIGN", (1, 1), (1, -1), "RIGHT"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7)
    ]))
    story.append(budget_table)

    # Tips and packing
    story.append(Paragraph("Travel tips", styles["SectionCustom"]))
    for tip in data.get("tips", []):
        story.append(Paragraph(f"&bull; {safe_pdf_text(tip)}", styles["BodyCustom"]))

    story.append(Paragraph("Packing checklist", styles["SectionCustom"]))
    for item in data.get("packing_checklist", []):
        story.append(Paragraph(f"[ ] {safe_pdf_text(item)}", styles["BodyCustom"]))

    story.append(Spacer(1, 12))
    story.append(Paragraph(
        "Disclaimer: AI-generated suggestions and prices are estimates, not live "
        "quotations or confirmed bookings. Images are illustrative. Please verify "
        "travel rules, prices, timings and availability before booking.",
        styles["SmallCustom"]
    ))

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


# ---------------------------------------------------------
# 8. INPUT FORM
# ---------------------------------------------------------
left, right = st.columns([2.05, 1], gap="large")

with left:
    with st.container(border=True):
        st.markdown('<div class="section-title">① Trip basics</div>', unsafe_allow_html=True)

        destination = st.text_input(
            "Destination",
            placeholder="e.g. Manali, Goa, Jaipur, Ladakh",
            key="destination_input"
        )

        c1, c2, c3 = st.columns(3)

        with c1:
            budget = st.number_input(
                "Total budget (INR)",
                min_value=1000,
                max_value=10000000,
                value=20000,
                step=1000
            )

        with c2:
            days = st.number_input(
                "Trip duration (days)",
                min_value=1,
                max_value=30,
                value=5,
                step=1
            )

        with c3:
            travelers = st.number_input(
                "Travellers",
                min_value=1,
                max_value=50,
                value=2,
                step=1
            )

    with st.container(border=True):
        st.markdown('<div class="section-title">② Travel style</div>', unsafe_allow_html=True)

        c1, c2 = st.columns(2)

        with c1:
            travel_style = st.radio(
                "Who is travelling?",
                ["Solo", "Couple", "Friends", "Family"],
                horizontal=True,
                index=2
            )

        with c2:
            food_preference = st.radio(
                "Food preference",
                ["Vegetarian", "Non-Vegetarian", "Both"],
                horizontal=True,
                index=2
            )

        transport = st.radio(
            "Preferred transport",
            ["Train", "Bus", "Flight", "Bike", "Car", "Not decided"],
            horizontal=True,
            index=0
        )

        season = st.radio(
            "Travel season",
            ["Any Season", "Summer", "Monsoon", "Winter", "Spring"],
            horizontal=True,
            index=0
        )

    with st.container(border=True):
        st.markdown('<div class="section-title">③ Your interests</div>', unsafe_allow_html=True)
        st.caption("Choose as many interests as you like.")

        interests = st.multiselect(
            "Select interests",
            [
                "Nature", "Food", "Historical Places", "Shopping",
                "Temples", "Adventure", "Mountains", "Beaches",
                "Wildlife", "Nightlife", "Photography", "Spiritual Places"
            ],
            default=["Nature", "Food"],
            label_visibility="collapsed"
        )

with right:
    with st.container(border=True):
        st.markdown('<div class="section-title">Your trip summary</div>', unsafe_allow_html=True)

        per_person_day = budget / max(int(days), 1) / max(int(travelers), 1)
        safe_destination = html.escape(destination.strip() or "Not selected")

        st.markdown(
            f'<div class="summary-line"><span>Destination</span><strong>{safe_destination}</strong></div>'
            f'<div class="summary-line"><span>Duration</span><strong>{int(days)} days</strong></div>'
            f'<div class="summary-line"><span>Travellers</span><strong>{int(travelers)} · {html.escape(travel_style)}</strong></div>'
            f'<div class="summary-line"><span>Budget</span><strong>₹{budget:,.0f}</strong></div>'
            f'<div class="summary-line"><span>Per person / day</span><strong>₹{per_person_day:,.0f}</strong></div>'
            f'<div class="summary-line"><span>Transport</span><strong>{html.escape(transport)}</strong></div>'
            f'<div class="summary-line"><span>Season</span><strong>{html.escape(season)}</strong></div>',
            unsafe_allow_html=True
        )

        if per_person_day < 1000:
            st.markdown(
                '<div class="summary-note"><b>Budget check:</b> Daily budget may be tight. '
                'The AI will prioritize affordable stays and activities.</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                '<div class="summary-note"><b>Budget check:</b> The AI will balance '
                'transport, stay, food and activities within your budget.</div>',
                unsafe_allow_html=True
            )

        generate_button = st.button(
            "✦ Generate my smart travel plan",
            use_container_width=True
        )

        st.caption("AI suggestions are estimates. Confirm prices, timings and availability before booking.")


# ---------------------------------------------------------
# 9. GENERATION ACTION
# ---------------------------------------------------------
if generate_button:
    if not destination.strip():
        st.error("Please enter your destination first.")
    elif not GOOGLE_API_KEY:
        st.error(
            "GOOGLE_API_KEY missing hai. Project folder ki .env file mein "
            "valid Gemini API key add karein."
        )
    else:
        try:
            with st.spinner("✈️ AI is creating your personalized travel plan..."):
                result = generate_trip_plan(
                    destination.strip(),
                    int(days),
                    float(budget),
                    int(travelers),
                    travel_style,
                    interests,
                    transport,
                    food_preference,
                    season
                )

                st.session_state["trip_data"] = result
                st.session_state["trip_destination"] = destination.strip()
                st.session_state["trip_inputs"] = {
                    "days": int(days),
                    "budget": float(budget),
                    "travelers": int(travelers),
                    "style": travel_style
                }

            st.success("Your personalized travel plan is ready!")

        except Exception as error:
            st.error(f"Plan generate nahi ho paya: {error}")
            st.exception(error)


# ---------------------------------------------------------
# 10. DISPLAY RESULTS
# ---------------------------------------------------------
if "trip_data" in st.session_state:
    data = st.session_state["trip_data"]
    result_destination = st.session_state["trip_destination"]
    trip_inputs = st.session_state.get("trip_inputs", {})

    st.markdown("---")
    st.markdown(
        f'<div class="hero-brand">YOUR PERSONALIZED JOURNEY</div>'
        f'<h2>Explore {html.escape(result_destination)}</h2>',
        unsafe_allow_html=True
    )

    with st.spinner("Loading destination photo..."):
        hero_image = get_place_image(result_destination, result_destination)

    if hero_image:
        st.image(hero_image, use_container_width=True)
    else:
        st.info(
            "Destination photo unavailable. Add a valid UNSPLASH_API_KEY "
            "to enable destination and place photos."
        )

    st.markdown("### ✨ Trip overview")
    st.write(data.get("overview", "Your trip plan is ready."))

    # Current weather is optional and is not a forecast for future travel dates.
    weather = get_weather(result_destination)

    if weather:
        st.markdown("### 🌤️ Current weather")
        w1, w2, w3, w4 = st.columns(4)
        w1.metric("Temperature", f'{weather["temperature"]} °C')
        w2.metric("Feels like", f'{weather["feels_like"]} °C')
        w3.metric("Humidity", f'{weather["humidity"]}%')
        w4.metric("Condition", weather["description"])
        st.caption("This is current weather, not a forecast for your travel dates.")
    elif not OPENWEATHER_API_KEY:
        st.caption("Add OPENWEATHER_API_KEY to enable the current weather card.")

    tabs = st.tabs([
        "📍 Places", "🏨 Stays", "🗓️ Itinerary",
        "🍽️ Food", "💰 Budget", "🎒 Tips & Packing"
    ])

    # Places
    with tabs[0]:
        st.markdown("### Places you can explore")
        attractions = data.get("attractions", [])

        if attractions:
            for place in attractions:
                if not isinstance(place, dict):
                    continue

                name = str(place.get("name", "Suggested place"))
                desc = str(place.get("description", "Details not provided."))
                category = str(place.get("category", "Attraction"))

                with st.container(border=True):
                    image_col, text_col = st.columns([1, 2])

                    with image_col:
                        image_url = get_place_image(name, result_destination)
                        if image_url:
                            st.image(image_url, use_container_width=True)
                        else:
                            st.caption("Place image unavailable")

                    with text_col:
                        st.markdown(f"**{name}**")
                        st.caption(category)
                        st.write(desc)
        else:
            st.info("No attractions returned. Please generate the plan again.")

    # Stays
    with tabs[1]:
        st.markdown("### Stay recommendations")
        hotels = data.get("hotels", [])

        if hotels:
            for hotel in hotels:
                if not isinstance(hotel, dict):
                    continue

                name = str(hotel.get("name", "Suggested stay"))

                with st.container(border=True):
                    image_col, text_col = st.columns([1, 2])

                    with image_col:
                        img = get_place_image(
                            name + " hotel accommodation",
                            result_destination
                        )
                        if img:
                            st.image(img, use_container_width=True)
                        else:
                            st.caption("Stay image unavailable")

                    with text_col:
                        st.markdown(f"**{name}**")
                        st.write(f'**Category:** {hotel.get("type", "Not specified")}')
                        st.write(f'**Estimated price:** {hotel.get("estimated_price", "Not specified")}')
                        st.write(hotel.get("reason", "Suitable option for your group."))

            st.caption(
                "Stay suggestions and prices are indicative, not live availability "
                "or confirmed bookings."
            )
        else:
            st.info("No stay suggestions returned.")

    # Itinerary
    with tabs[2]:
        st.markdown("### Your day-by-day itinerary")

        for day in data.get("itinerary", []):
            if not isinstance(day, dict):
                continue

            day_no = day.get("day", "")
            title = day.get("title", "Explore the destination")

            with st.expander(
                f"Day {day_no}: {title}",
                expanded=(str(day_no) == "1")
            ):
                activities = day.get("activities", [])

                if activities:
                    for activity in activities:
                        st.markdown(f"- {activity}")
                else:
                    st.write("Explore the destination at your own pace.")

    # Food
    with tabs[3]:
        st.markdown("### Local food to try")
        food_items = data.get("food", [])

        if food_items:
            food_cols = st.columns(2)

            for index, food in enumerate(food_items):
                if not isinstance(food, dict):
                    continue

                with food_cols[index % 2]:
                    with st.container(border=True):
                        st.markdown(f'**🍴 {food.get("name", "Local dish")}**')
                        st.write(
                            food.get(
                                "description",
                                "Try this local specialty during your visit."
                            )
                        )
        else:
            st.info("No food recommendations returned.")

    # Budget
    with tabs[4]:
        st.markdown("### Estimated budget breakdown")
        budget_data = data.get("budget_breakdown", {})
        rows = []

        for key, value in budget_data.items():
            try:
                rows.append({
                    "Category": str(key).replace("_", " ").title(),
                    "Amount (INR)": float(value)
                })
            except (TypeError, ValueError):
                continue

        if rows:
            df = pd.DataFrame(rows)
            total_estimate = df["Amount (INR)"].sum()

            b1, b2, b3 = st.columns(3)
            b1.metric("AI estimated total", f"₹{total_estimate:,.0f}")
            b2.metric("Your budget", f'₹{trip_inputs.get("budget", 0):,.0f}')

            denominator = max(
                trip_inputs.get("travelers", 1) * trip_inputs.get("days", 1),
                1
            )
            b3.metric(
                "Per person / day",
                f"₹{total_estimate / denominator:,.0f}"
            )

            chart_col, table_col = st.columns([1.2, 1])

            with chart_col:
                fig = px.pie(
                    df,
                    names="Category",
                    values="Amount (INR)",
                    hole=0.48
                )
                fig.update_layout(
                    margin=dict(t=20, b=10, l=10, r=10),
                    legend_title_text=""
                )
                st.plotly_chart(fig, use_container_width=True)

            with table_col:
                st.dataframe(df, use_container_width=True, hide_index=True)

            selected_budget = trip_inputs.get("budget", 0)

            if selected_budget and total_estimate > selected_budget * 1.10:
                st.warning(
                    "AI estimate tumhare selected budget se zyada hai. "
                    "Days kam karne ya budget badhane par vichar karo."
                )
            elif selected_budget and total_estimate < selected_budget * 0.85:
                st.info(
                    "Estimate selected budget se kam hai. Actual costs booking "
                    "time aur route ke hisaab se badal sakte hain."
                )
        else:
            st.info("Budget breakdown available nahi hai.")

        st.caption("All figures are AI-generated estimates, not live quotations.")

    # Tips and packing
    with tabs[5]:
        st.markdown("### Travel tips")

        for tip in data.get("tips", []):
            st.markdown(f"- {tip}")

        st.divider()
        st.markdown("### Packing checklist")

        packing = data.get("packing_checklist", [])

        if packing:
            pcols = st.columns(2)
            for index, item in enumerate(packing):
                with pcols[index % 2]:
                    st.checkbox(str(item), key=f"packing_{index}")
        else:
            st.info("No packing list returned.")

        st.divider()
        st.markdown("### Download your travel plan")

        # Build the PDF only when the user clicks the PDF button.
        if st.button("📄 Prepare PDF travel guide", use_container_width=True):
            try:
                with st.spinner("Creating your PDF with available place photos..."):
                    pdf_bytes = build_travel_pdf(
                        data,
                        result_destination,
                        trip_inputs,
                        hero_image
                    )
                    st.session_state["travel_pdf_bytes"] = pdf_bytes

                st.success("Your PDF travel guide is ready.")

            except Exception as error:
                st.error(f"PDF create nahi ho payi: {error}")
                st.exception(error)

        if st.session_state.get("travel_pdf_bytes"):
            safe_filename = re.sub(
                r"[^a-zA-Z0-9_-]",
                "_",
                result_destination
            ).strip("_") or "travel"

            st.download_button(
                "⬇️ Download travel plan (PDF)",
                data=st.session_state["travel_pdf_bytes"],
                file_name=f"{safe_filename}_travel_plan.pdf",
                mime="application/pdf",
                use_container_width=True
            )

else:
    st.markdown("---")
    with st.container(border=True):
        st.markdown("### 🌍 Your next adventure starts here")
        st.write(
            "Fill in your destination, budget and travel preferences. "
            "The planner will prepare places, stay ideas, a full itinerary, "
            "local food, budget estimates and a packing checklist."
        )
        st.caption(
            "Gemini API key is required to generate plans. Unsplash and "
            "OpenWeather keys enable optional photos and current weather."
        )
