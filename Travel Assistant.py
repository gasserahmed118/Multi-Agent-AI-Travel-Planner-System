# -*- coding: utf-8 -*-

# Installation
"""

!pip uninstall -y torch torchvision torchaudio transformers -q

!pip install -q \
    torch==2.6.0 \
    torchvision==0.21.0 \
    torchaudio==2.6.0 \
    transformers==4.49.0 \
    accelerate

"""# Imports"""

import requests
import os
import streamlit as st
import smtplib
import math
import time

from typing import TypedDict

from transformers import pipeline

from langgraph.graph import StateGraph, START, END

from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer
)
from reportlab.lib.styles import getSampleStyleSheet

"""# Loading Geoapify

"""

GEOAPIFY_API_KEY = "9cf36ac261cb4104b53827e18f3ba3b9"

def geoapify_places(
    lat,
    lon,
    category,
    radius=10000,
    limit=10
):

    url = "https://api.geoapify.com/v2/places"

    params = {
        "categories": category,
        "filter": f"circle:{lon},{lat},{radius}",
        "limit": limit,
        "apiKey": GEOAPIFY_API_KEY
    }

    try:

        response = requests.get(
            url,
            params=params,
            timeout=20
        )

        response.raise_for_status()

        data = response.json()

        return data.get(
            "features",
            []
        )

    except Exception as e:

        print(
            f"Geoapify API Error: {e}"
        )

        return []

"""# Loading the model"""

@st.cache_resource
def load_model():
    return pipeline(
        "text-generation",
        model="Qwen/Qwen2.5-1.5B-Instruct",
        max_new_tokens=700,
        temperature=0.7
    )

generator = load_model()


def ask_llm(prompt):
    result = generator(prompt)[0]["generated_text"]

    if result.startswith(prompt):
        result = result[len(prompt):]

    return result.strip()

"""# Input of the user"""

def get_user_input():

    print("=" * 60)
    print(" AI TRAVEL PLANNER")
    print("=" * 60)

    def get_input(prompt):
        value = input(prompt).strip()

        if value.lower() == "exit":
            print("\n Exiting AI Travel Planner...")
            raise SystemExit

        return value

    # ==========================================
    # USER INPUT
    # ==========================================

    destination = get_input(
        "Destination: "
    )

    days = get_input(
        "Number of days: "
    )

    budget = get_input(
        "Total budget in USD: "
    )

    travelers = get_input(
        "Number of travelers: "
    )

    interests = get_input(
        "Interests (history, food, shopping, nature): "
    )

    travel_style = get_input(
        "Travel style (budget/moderate/luxury): "
    )

    user_places = get_input(
        "Your preferred places (optional, comma separated): "
    )

    user_restaurants = get_input(
        "Your preferred restaurants (optional, comma separated): "
    )

    user_hotels = get_input(
        "Your preferred hotels (optional, comma separated): "
    )

    email = get_input(
        "Email for report (optional): "
    )

    # ==========================================
    # RETURN STATE
    # ==========================================

    return {

        "destination": destination,

        "days": int(days),

        "budget": float(budget),

        "travelers": int(travelers),

        "interests": interests,

        "travel_style": travel_style,

        "user_places": user_places,

        "user_restaurants": user_restaurants,

        "user_hotels": user_hotels,

        "email": email
    }

"""# Travel state Func"""

class TravelState(TypedDict, total=False):

    # =========================
    # USER INPUT
    # =========================

    destination: str
    days: int
    budget: float
    travelers: int
    interests: str
    travel_style: str
    email: str

    # =========================
    # LOCATION
    # =========================

    latitude: float
    longitude: float
    country: str

    # =========================
    # API DATA
    # =========================

    weather: str

    places: str
    places_data: list

    restaurants: str

    hotels: str

    currency: str

    transportation: str

    # =========================
    # AI RESULTS
    # =========================

    recommendations: str

    budget_plan: str

    itinerary: str

    final_report: str

    # =========================
    # OUTPUT
    # =========================

    pdf_file: str

def safe_get(
    url,
    params=None,
    timeout=20,
    retries=2
):

    for attempt in range(retries + 1):

        try:

            response = requests.get(
                url,
                params=params,
                timeout=timeout
            )

            response.raise_for_status()

            return response.json()

        except requests.exceptions.RequestException as e:

            print(
                f" API request failed "
                f"(attempt {attempt + 1}/{retries + 1})"
            )

            if attempt < retries:

                time.sleep(2)

            else:

                print(
                    f" API unavailable: {url}"
                )

                return None

        except Exception as e:

            print(
                f"Unexpected API error: {e}"
            )

            return None

"""# Planner Agent"""

def planner_agent(state):

    print("\n" + "=" * 60)
    print(" PLANNER AGENT")
    print("=" * 60)

    print("Destination:", state["destination"])
    print("Days:", state["days"])
    print("Budget:", state["budget"])
    print("Travelers:", state["travelers"])
    print("Interests:", state["interests"])
    print("Style:", state["travel_style"])

    print("\n✓ Trip request analyzed")

    return state

"""# Location Agent"""

def location_agent(state):

    print("\n LOCATION AGENT")

    destination = state["destination"]

    url = "https://geocoding-api.open-meteo.com/v1/search"

    params = {
        "name": destination,
        "count": 1,
        "language": "en",
        "format": "json"
    }

    response = requests.get(
        url,
        params=params,
        timeout=15
    )

    response.raise_for_status()

    data = response.json()

    if "results" not in data:
        raise Exception(
            f"Could not find destination: {destination}"
        )

    location = data["results"][0]

    state["latitude"] = location["latitude"]
    state["longitude"] = location["longitude"]

    state["country"] = location.get(
        "country",
        ""
    )

    print("✓ Destination found")
    print("Country:", state["country"])
    print("Latitude:", state["latitude"])
    print("Longitude:", state["longitude"])

    return state

"""# Weather Agent"""

def weather_agent(state):

    print("\n WEATHER AGENT")

    lat = state["latitude"]
    lon = state["longitude"]

    url = "https://api.open-meteo.com/v1/forecast"

    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": (
            "temperature_2m_max,"
            "temperature_2m_min,"
            "precipitation_probability_max,"
            "weather_code"
        ),
        "forecast_days": min(
            state["days"],
            16
        ),
        "timezone": "auto"
    }

    response = requests.get(
        url,
        params=params,
        timeout=15
    )

    response.raise_for_status()

    data = response.json()

    daily = data["daily"]

    weather_lines = []

    for i in range(len(daily["time"])):

        line = (
            f"Date: {daily['time'][i]} | "
            f"Min: {daily['temperature_2m_min'][i]}°C | "
            f"Max: {daily['temperature_2m_max'][i]}°C | "
            f"Rain: {daily['precipitation_probability_max'][i]}%"
        )

        weather_lines.append(line)

    state["weather"] = "\n".join(
        weather_lines
    )

    print("✓ Weather data retrieved")

    return state

"""# Places Agent"""

def places_agent(state):

    print("\n PLACES AGENT")

    lat = state.get("latitude")
    lon = state.get("longitude")

    places = []

    # ==========================================
    # USER PROVIDED PLACES
    # ==========================================

    user_places = state.get(
        "user_places",
        ""
    )

    if user_places:

        for place in user_places.split(","):

            place = place.strip()

            if place:

                places.append({
                    "name": place,
                    "lat": None,
                    "lon": None,
                    "source": "user"
                })

    # ==========================================
    # GEOAPIFY API
    # ==========================================

    if lat is not None and lon is not None:

        api_places = geoapify_places(
            lat,
            lon,
            "tourism",
            radius=15000,
            limit=15
        )

        for feature in api_places:

            props = feature.get(
                "properties",
                {}
            )

            name = props.get(
                "name"
            )

            if not name:
                continue

            places.append({
                "name": name,
                "lat": props.get("lat"),
                "lon": props.get("lon"),
                "address": props.get(
                    "formatted",
                    ""
                ),
                "source": "Geoapify API"
            })

        if api_places:

            print(
                f"✓ Places retrieved: "
                f"{len(api_places)}"
            )

        else:

            print(
                " No places returned by API"
            )

    # ==========================================
    # REMOVE DUPLICATES
    # ==========================================

    unique = {}

    for place in places:

        name = place["name"]

        if name not in unique:

            unique[name] = place

    places = list(
        unique.values()
    )

    # ==========================================
    # SAVE
    # ==========================================

    state["places_data"] = places

    if places:

        state["places"] = "\n".join(
            f"- {p['name']}"
            for p in places[:20]
        )

        print(
            f"✓ Total places: {len(places)}"
        )

    else:

        state["places"] = (
            "No attraction data available."
        )

        print(
            " No attraction data available."
        )

    return state

"""# Restaurant Agent"""

def restaurant_agent(state):

    print("\n RESTAURANT AGENT")

    lat = state.get("latitude")
    lon = state.get("longitude")

    restaurants = []

    # ==========================================
    # USER DATA
    # ==========================================

    user_restaurants = state.get(
        "user_restaurants",
        ""
    )

    if user_restaurants:

        for restaurant in user_restaurants.split(","):

            restaurant = restaurant.strip()

            if restaurant:

                restaurants.append({
                    "name": restaurant,
                    "source": "user"
                })

    # ==========================================
    # GEOAPIFY
    # ==========================================

    if lat is not None and lon is not None:

        api_restaurants = geoapify_places(
            lat,
            lon,
            "catering.restaurant",
            radius=10000,
            limit=15
        )

        for feature in api_restaurants:

            props = feature.get(
                "properties",
                {}
            )

            name = props.get(
                "name"
            )

            if not name:
                continue

            restaurants.append({
                "name": name,
                "address": props.get(
                    "formatted",
                    ""
                ),
                "lat": props.get("lat"),
                "lon": props.get("lon"),
                "source": "Geoapify API"
            })

        if api_restaurants:

            print(
                f"✓ Restaurants retrieved: "
                f"{len(api_restaurants)}"
            )

        else:

            print(
                "⚠️ No restaurants returned"
            )

    # ==========================================
    # REMOVE DUPLICATES
    # ==========================================

    unique = {}

    for restaurant in restaurants:

        name = restaurant["name"]

        if name not in unique:

            unique[name] = restaurant

    restaurants = list(
        unique.values()
    )

    # ==========================================
    # SAVE
    # ==========================================

    if restaurants:

        state["restaurants"] = "\n".join(
            f"- {r['name']}"
            for r in restaurants[:20]
        )

        print(
            f"✓ Total restaurants: "
            f"{len(restaurants)}"
        )

    else:

        state["restaurants"] = (
            "No restaurant data available."
        )

        print(
            "⚠️ No restaurant data available."
        )

    return state

"""# Hotel Agent"""

def hotel_agent(state):

    print("\n HOTEL AGENT")

    lat = state.get("latitude")
    lon = state.get("longitude")

    hotels = []

    # ==========================================
    # USER DATA
    # ==========================================

    user_hotels = state.get(
        "user_hotels",
        ""
    )

    if user_hotels:

        for hotel in user_hotels.split(","):

            hotel = hotel.strip()

            if hotel:

                hotels.append({
                    "name": hotel,
                    "source": "user"
                })

    # ==========================================
    # GEOAPIFY
    # ==========================================

    if lat is not None and lon is not None:

        api_hotels = geoapify_places(
            lat,
            lon,
            "accommodation.hotel",
            radius=10000,
            limit=15
        )

        for feature in api_hotels:

            props = feature.get(
                "properties",
                {}
            )

            name = props.get(
                "name"
            )

            if not name:
                continue

            hotels.append({
                "name": name,
                "address": props.get(
                    "formatted",
                    ""
                ),
                "lat": props.get("lat"),
                "lon": props.get("lon"),
                "source": "Geoapify API"
            })

        if api_hotels:

            print(
                f"✓ Hotels retrieved: "
                f"{len(api_hotels)}"
            )

        else:

            print(
                " No hotels returned"
            )

    # ==========================================
    # REMOVE DUPLICATES
    # ==========================================

    unique = {}

    for hotel in hotels:

        name = hotel["name"]

        if name not in unique:

            unique[name] = hotel

    hotels = list(
        unique.values()
    )

    # ==========================================
    # SAVE
    # ==========================================

    if hotels:

        state["hotels"] = "\n".join(
            f"- {h['name']}"
            for h in hotels[:20]
        )

        print(
            f"✓ Total hotels: {len(hotels)}"
        )

    else:

        state["hotels"] = (
            "No hotel data available."
        )

        print(
            " No hotel data available."
        )

    return state

"""# Currency Agent"""

def currency_agent(state):

    print("\n CURRENCY AGENT")

    country = state.get("country", "Unknown")

    # Country → Currency
    currency_map = {
    "Egypt": "EGP",
    "Turkey": "TRY",
    "Republic of Türkiye": "TRY",
    "Türkiye": "TRY",

    "United Kingdom": "GBP",

    "France": "EUR",
    "Germany": "EUR",
    "Italy": "EUR",
    "Spain": "EUR",
    "Portugal": "EUR",
    "Netherlands": "EUR",

    "United States": "USD",
    "United States of America": "USD",

    "Canada": "CAD",
    "Japan": "JPY"
}
    target_currency = currency_map.get(country)

    # ------------------------------------------
    # Unknown currency
    # ------------------------------------------

    if not target_currency:

        state["currency"] = (
            "Local currency could not be determined."
        )

        print(" Currency could not be determined.")

        return state

    # ------------------------------------------
    # USD
    # ------------------------------------------

    if target_currency == "USD":

        state["currency"] = "1 USD = 1 USD"

        print("✓ Currency: USD")

        return state

    # ------------------------------------------
    # ExchangeRate API
    # ------------------------------------------

    url = (
        "https://open.er-api.com/v6/latest/USD"
    )

    try:

        response = requests.get(
            url,
            timeout=15
        )

        response.raise_for_status()

        data = response.json()

        # Check API response
        if data.get("result") != "success":

            raise Exception(
                "Currency API returned an unsuccessful response."
            )

        rates = data.get(
            "rates",
            {}
        )

        rate = rates.get(
            target_currency
        )

        # --------------------------------------
        # Currency not found
        # --------------------------------------

        if rate is None:

            state["currency"] = (
                f"Exchange rate unavailable "
                f"for {target_currency}."
            )

            print(
                f" Exchange rate unavailable "
                f"for {target_currency}"
            )

            return state

        # --------------------------------------
        # Success
        # --------------------------------------

        state["currency"] = (
            f"1 USD = {rate:.2f} "
            f"{target_currency}"
        )

        print(
            f"✓ {state['currency']}"
        )

        return state

    # ------------------------------------------
    # Error Handling
    # ------------------------------------------

    except requests.exceptions.Timeout:

        print(" Currency API timeout.")

        state["currency"] = (
            "Exchange rate temporarily unavailable."
        )

        return state

    except requests.exceptions.HTTPError as e:

        print(
            f" Currency API HTTP Error: {e}"
        )

        state["currency"] = (
            "Exchange rate temporarily unavailable."
        )

        return state

    except requests.exceptions.RequestException as e:

        print(
            f" Currency API Request Error: {e}"
        )

        state["currency"] = (
            "Exchange rate temporarily unavailable."
        )

        return state

    except Exception as e:

        print(
            f" Currency Agent Error: {e}"
        )

        state["currency"] = (
            "Exchange rate unavailable."
        )

        return state

"""# Transportation Agent"""

def calculate_distance(
    lat1,
    lon1,
    lat2,
    lon2
):

    url = (
        f"https://router.project-osrm.org/"
        f"route/v1/driving/"
        f"{lon1},{lat1};{lon2},{lat2}"
    )

    params = {
        "overview": "false"
    }

    response = requests.get(
        url,
        params=params,
        timeout=15
    )

    response.raise_for_status()

    data = response.json()

    if not data.get("routes"):
        return None

    distance_km = (
        data["routes"][0]["distance"]
        / 1000
    )

    duration_min = (
        data["routes"][0]["duration"]
        / 60
    )

    return distance_km, duration_min

def transportation_agent(state):

    print("\n TRANSPORTATION AGENT")

    places = state.get(
        "places_data",
        []
    )

    lat = state.get("latitude")
    lon = state.get("longitude")

    results = []

    # ==========================================
    # CHECK LOCATION
    # ==========================================

    if not lat or not lon:

        state["transportation"] = (
            "Transportation data unavailable."
        )

        return state

    # ==========================================
    # ROUTING API
    # ==========================================

    for place in places[:10]:

        place_lat = place.get("lat")
        place_lon = place.get("lon")

        # User-provided places may not
        # have coordinates
        if (
            place_lat is None
            or place_lon is None
        ):
            continue

        try:

            url = (
                "https://router.project-osrm.org/"
                "route/v1/driving/"
                f"{lon},{lat};"
                f"{place_lon},{place_lat}"
            )

            params = {
                "overview": "false"
            }

            data = safe_get(
                url,
                params=params,
                timeout=20
            )

            if not data:

                continue

            routes = data.get(
                "routes",
                []
            )

            if not routes:

                continue

            route = routes[0]

            distance = (
                route["distance"] / 1000
            )

            duration = (
                route["duration"] / 60
            )

            results.append(
                f"- {place['name']}: "
                f"{distance:.1f} km, "
                f"{duration:.0f} minutes by car"
            )

        except Exception as e:

            print(
                f" Routing error for "
                f"{place['name']}: {e}"
            )

            continue

    # ==========================================
    # FALLBACK
    # ==========================================

    if results:

        state["transportation"] = (
            "\n".join(results)
        )

        print(
            "✓ Transportation data retrieved"
        )

    else:

        state["transportation"] = (
            "Exact transportation data "
            "is unavailable. "
            "Use local taxi, metro, bus, "
            "or walking depending on distance."
        )

        print(
            " Routing API unavailable."
        )

    return state

"""# Recommendation Agent"""

def recommendation_agent(state):

    print("\n RECOMMENDATION AGENT")

    destination = state.get(
        "destination",
        "Unknown"
    )

    interests = state.get(
        "interests",
        ""
    )

    travel_style = state.get(
        "travel_style",
        "moderate"
    )

    places = state.get(
        "places",
        ""
    )

    restaurants = state.get(
        "restaurants",
        ""
    )

    hotels = state.get(
        "hotels",
        ""
    )

    # ==========================================
    # USER-PROVIDED DATA
    # ==========================================

    user_places = state.get(
        "user_places",
        ""
    )

    user_restaurants = state.get(
        "user_restaurants",
        ""
    )

    user_hotels = state.get(
        "user_hotels",
        ""
    )

    # ==========================================
    # BUILD RECOMMENDATIONS
    # ==========================================

    recommendations = []

    recommendations.append(
        f"Travel recommendations for {destination}:"
    )

    # ------------------------------------------
    # Interests
    # ------------------------------------------

    if interests:

        recommendations.append(
            f"\nYour interests: {interests}"
        )

    # ------------------------------------------
    # Places
    # ------------------------------------------

    if user_places:

        recommendations.append(
            "\n User's preferred places:"
        )

        for place in user_places.split(","):

            place = place.strip()

            if place:

                recommendations.append(
                    f"- {place}"
                )

    elif places:

        recommendations.append(
            "\n Recommended attractions:"
        )

        recommendations.append(
            places
        )

    else:

        recommendations.append(
            "\n Attraction information "
            "is currently unavailable."
        )

    # ------------------------------------------
    # Restaurants
    # ------------------------------------------

    if user_restaurants:

        recommendations.append(
            "\n User's preferred restaurants:"
        )

        for restaurant in user_restaurants.split(","):

            restaurant = restaurant.strip()

            if restaurant:

                recommendations.append(
                    f"- {restaurant}"
                )

    elif restaurants:

        recommendations.append(
            "\n Recommended restaurants:"
        )

        recommendations.append(
            restaurants
        )

    else:

        recommendations.append(
            "\n Restaurant information "
            "is currently unavailable."
        )

    # ------------------------------------------
    # Hotels
    # ------------------------------------------

    if user_hotels:

        recommendations.append(
            "\n User's preferred hotels:"
        )

        for hotel in user_hotels.split(","):

            hotel = hotel.strip()

            if hotel:

                recommendations.append(
                    f"- {hotel}"
                )

    elif hotels:

        recommendations.append(
            "\n Recommended hotels:"
        )

        recommendations.append(
            hotels
        )

    else:

        recommendations.append(
            "\n Hotel information "
            "is currently unavailable."
        )

    # ------------------------------------------
    # Travel Style
    # ------------------------------------------

    recommendations.append(
        f"\n Travel style: {travel_style}"
    )

    # ==========================================
    # FINAL RESULT
    # ==========================================

    state["recommendations"] = (
        "\n".join(recommendations)
    )

    print("✓ Recommendations generated")

    return state

"""# Budget Agent"""

def budget_agent(state):

    print("\n BUDGET AGENT")

    prompt = f"""
You are a travel budget planning agent.

Destination:
{state['destination']}

Days:
{state['days']}

Travelers:
{state['travelers']}

Total Budget:
${state['budget']}

Travel Style:
{state['travel_style']}

Currency:
{state['currency']}

Recommended hotels:
{state['hotels']}

Recommended restaurants:
{state['restaurants']}

Create a practical budget plan.

Categories:

1. Accommodation
2. Food
3. Transportation
4. Attractions
5. Emergency
6. Other

The total must NOT exceed:
${state['budget']}

Return:

Category | Amount | Percentage

Then provide a short explanation.
"""

    budget_plan = ask_llm(prompt)

    state["budget_plan"] = budget_plan

    return state

"""# Itinerary Agent"""

def itinerary_agent(state):

    print("\n ITINERARY AGENT")

    prompt = f"""
You are an expert travel itinerary planner.

Create a realistic {state['days']}-day itinerary.

TRAVELER
========

Destination:
{state['destination']}

Travelers:
{state['travelers']}

Interests:
{state['interests']}

Travel Style:
{state['travel_style']}

Budget:
${state['budget']}


REAL DATA
=========

Weather:
{state['weather']}

Attractions:
{state['places']}

Restaurants:
{state['restaurants']}

Hotels:
{state['hotels']}

Transportation:
{state['transportation']}

Currency:
{state['currency']}


RECOMMENDATIONS
===============

{state['recommendations']}


BUDGET PLAN
===========

{state['budget_plan']}


CREATE THE ITINERARY
====================

For every day include:

Morning
Afternoon
Evening
Restaurant
Transportation
Estimated spending

Rules:

- Do not invent places.
- Use real retrieved attractions.
- Use real retrieved restaurants.
- Consider weather.
- Respect the budget.
- Match activities to the user's interests.
- Avoid unrealistic schedules.
"""

    itinerary = ask_llm(prompt)

    state["itinerary"] = itinerary

    return state

"""# Report Agent"""

def report_agent(state):

    print("\n REPORT AGENT")

    prompt = f"""
Create a professional travel report.

Destination:
{state['destination']}, {state['country']}

Trip Duration:
{state['days']} days

Travelers:
{state['travelers']}

Budget:
${state['budget']}

Interests:
{state['interests']}

Travel Style:
{state['travel_style']}

Weather:
{state['weather']}

Currency:
{state['currency']}

Recommendations:
{state['recommendations']}

Budget Plan:
{state['budget_plan']}

Itinerary:
{state['itinerary']}

Create the following sections:

1. Trip Overview
2. Weather Information
3. Recommended Attractions
4. Restaurant Recommendations
5. Hotel Recommendations
6. Transportation
7. Budget Plan
8. Daily Itinerary
9. Travel Tips

Write a concise professional report.
"""

    report = ask_llm(prompt)

    state["final_report"] = report

    return state

"""# PDF Generator"""

def create_pdf(state):

    print("\n CREATING PDF REPORT")

    filename = "AI_Travel_Planner_Report.pdf"

    doc = SimpleDocTemplate(
        filename,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    story = []

    title = (
        f"AI Travel Planner - "
        f"{state['destination']}"
    )

    story.append(
        Paragraph(
            title,
            styles["Title"]
        )
    )

    story.append(
        Spacer(1, 20)
    )

    overview = f"""
    Destination: {state['destination']}<br/>
    Country: {state['country']}<br/>
    Duration: {state['days']} days<br/>
    Travelers: {state['travelers']}<br/>
    Budget: ${state['budget']}<br/>
    Interests: {state['interests']}<br/>
    Travel Style: {state['travel_style']}
    """

    story.append(
        Paragraph(
            overview,
            styles["BodyText"]
        )
    )

    story.append(
        Spacer(1, 20)
    )

    sections = [
        (
            "Weather",
            state["weather"]
        ),
        (
            "Recommendations",
            state["recommendations"]
        ),
        (
            "Budget Plan",
            state["budget_plan"]
        ),
        (
            "Itinerary",
            state["itinerary"]
        )
    ]

    for title, content in sections:

        story.append(
            Paragraph(
                title,
                styles["Heading2"]
            )
        )

        story.append(
            Spacer(1, 10)
        )

        content = (
            content
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace("\n", "<br/>")
        )

        story.append(
            Paragraph(
                content,
                styles["BodyText"]
            )
        )

        story.append(
            Spacer(1, 20)
        )

    doc.build(story)

    state["pdf_file"] = filename

    print(
        f"✓ PDF created: {filename}"
    )

    return state

"""# Testing Geoapify"""

test_places = geoapify_places(
    30.0444,
    31.2357,
    "tourism",
    radius=10000,
    limit=5
)

print("Number of places:", len(test_places))

for place in test_places:

    props = place.get(
        "properties",
        {}
    )

    print(
        props.get("name"),
        "|",
        props.get("formatted")
    )

test_restaurants = geoapify_places(
    30.0444,
    31.2357,
    "catering.restaurant",
    radius=5000,
    limit=5
)

print(
    "Restaurants:",
    len(test_restaurants)
)

for restaurant in test_restaurants:

    props = restaurant.get(
        "properties",
        {}
    )

    print(
        props.get("name")
    )

test_hotels = geoapify_places(
    30.0444,
    31.2357,
    "accommodation.hotel",
    radius=5000,
    limit=5
)

print(
    "Hotels:",
    len(test_hotels)
)

for hotel in test_hotels:

    props = hotel.get(
        "properties",
        {}
    )

    print(
        props.get("name")
    )

"""# Build The Multi-Agent  Graph"""

from langgraph.graph import StateGraph, START, END

workflow = StateGraph(TravelState)

# ==========================================
# ADD AGENTS
# ==========================================

workflow.add_node(
    "planner",
    planner_agent
)

workflow.add_node(
    "location",
    location_agent
)

workflow.add_node(
    "weather",
    weather_agent
)

workflow.add_node(
    "places",
    places_agent
)

workflow.add_node(
    "restaurants",
    restaurant_agent
)

workflow.add_node(
    "hotels",
    hotel_agent
)

workflow.add_node(
    "currency",
    currency_agent
)

workflow.add_node(
    "transportation",
    transportation_agent
)

workflow.add_node(
    "recommendation",
    recommendation_agent
)

workflow.add_node(
    "budget",
    budget_agent
)

workflow.add_node(
    "itinerary",
    itinerary_agent
)

workflow.add_node(
    "report",
    report_agent
)

workflow.add_node(
    "pdf",
    create_pdf
)

print(" All agents added")

# ==========================================
# SEQUENTIAL WORKFLOW
# ==========================================

workflow.add_edge(
    START,
    "planner"
)

workflow.add_edge(
    "planner",
    "location"
)

workflow.add_edge(
    "location",
    "weather"
)

workflow.add_edge(
    "weather",
    "places"
)

workflow.add_edge(
    "places",
    "restaurants"
)

workflow.add_edge(
    "restaurants",
    "hotels"
)

workflow.add_edge(
    "hotels",
    "currency"
)

workflow.add_edge(
    "currency",
    "transportation"
)

workflow.add_edge(
    "transportation",
    "recommendation"
)

workflow.add_edge(
    "recommendation",
    "budget"
)

workflow.add_edge(
    "budget",
    "itinerary"
)

workflow.add_edge(
    "itinerary",
    "report"
)

workflow.add_edge(
    "report",
    "pdf"
)

workflow.add_edge(
    "pdf",
    END
)

print("Workflow edges created")

app = workflow.compile()

print(
    " Travel Planner compiled successfully!"
)

from IPython.display import Image, display

try:

    display(
        Image(
            app.get_graph().draw_mermaid_png()
        )
    )

except Exception as e:

    print("Could not display graph.")
    print(e)

"""# Try user input"""

user_data = get_user_input()

result = app.invoke(
    user_data
)

"""# Final Generated report"""

print("\n")
print("=" * 70)
print(" FINAL TRAVEL PLAN")
print("=" * 70)

print(
    result["final_report"]
)

"""# Dawnload pdf file"""

from google.colab import files

files.download(
    result["pdf_file"]
)

"""# Testing all the workfow"""

def project_validation():

    print("\n")
    print("=" * 60)
    print(" PROJECT TESTING & VALIDATION")
    print("=" * 60)

    scenarios = [

        {
            "name": "Normal Travel Request",
            "data": {
                "destination": "Istanbul",
                "days": 5,
                "budget": 1000.0,
                "travelers": 2,
                "interests": "food, history",
                "travel_style": "budget",
                "user_places": "Hagia Sophia",
                "user_restaurants": "Turkish Kitchen",
                "user_hotels": "",
                "email": ""
            }
        },

        {
            "name": "User Data Only",
            "data": {
                "destination": "Cairo",
                "days": 3,
                "budget": 500.0,
                "travelers": 2,
                "interests": "history",
                "travel_style": "budget",
                "user_places": "Pyramids, Egyptian Museum",
                "user_restaurants": "Egyptian Kitchen",
                "user_hotels": "",
                "email": ""
            }
        },

        {
            "name": "Minimal User Input",
            "data": {
                "destination": "Rome",
                "days": 4,
                "budget": 800.0,
                "travelers": 2,
                "interests": "history",
                "travel_style": "moderate",
                "user_places": "",
                "user_restaurants": "",
                "user_hotels": "",
                "email": ""
            }
        }
    ]

    passed = 0

    print()

    for scenario in scenarios:

        print("-" * 60)
        print(
            f" {scenario['name']}"
        )

        try:

            result = app.invoke(
                scenario["data"]
            )

            valid = (
                result is not None
                and
                len(
                    result.get(
                        "final_report",
                        ""
                    )
                ) > 0
            )

            if valid:

                print("✅ PASSED")
                passed += 1

            else:

                print("❌ FAILED")

        except Exception as e:

            print("❌ FAILED")
            print(f"Error: {e}")

    print("\n")
    print("=" * 60)
    print("📊 FINAL VALIDATION")
    print("=" * 60)

    total = len(scenarios)

    print(
        f"Passed: {passed}/{total}"
    )

    print(
        f"Success Rate: "
        f"{(passed / total) * 100:.1f}%"
    )

    if passed == total:

        print(
            "\n PROJECT VALIDATION PASSED"
        )

    else:

        print(
            "\n PROJECT NEEDS IMPROVEMENT"
        )

project_validation()

# ==========================================
# STREAMLIT APPLICATION
# ==========================================

st.set_page_config(
    page_title="AI Travel Planner",
    page_icon="✈️",
    layout="wide"
)

st.title("✈️ AI Travel Planner")
st.markdown(
    "### Plan your journey with AI-powered travel agents."
)

st.divider()

# ==========================================
# TRIP CONFIGURATION
# ==========================================

st.sidebar.title("🌍 Trip Configuration")

with st.sidebar.form("travel_form"):

    destination = st.text_input(
        "Destination",
        placeholder="e.g. Istanbul"
    )

    col1, col2 = st.columns(2)

    with col1:
        days = st.number_input(
            "Number of Days",
            min_value=1,
            max_value=16,
            value=5
        )

    with col2:
        travelers = st.number_input(
            "Travelers",
            min_value=1,
            value=2
        )

    budget = st.number_input(
        "Total Budget (USD)",
        min_value=1.0,
        value=1000.0,
        step=100.0
    )

    interests = st.multiselect(
        "Your Interests",
        [
            "History",
            "Food",
            "Shopping",
            "Nature",
            "Adventure",
            "Culture"
        ]
    )

    travel_style = st.selectbox(
        "Travel Style",
        ["budget", "moderate", "luxury"]
    )

    st.divider()

    user_places = st.text_area(
        "Preferred Attractions",
        placeholder="e.g. Hagia Sophia, Blue Mosque"
    )

    user_restaurants = st.text_area(
        "Preferred Restaurants",
        placeholder="Enter restaurant names..."
    )

    user_hotels = st.text_area(
        "Preferred Hotels",
        placeholder="Enter hotel names..."
    )

    generate = st.form_submit_button(
        "🚀 Generate Travel Plan",
        use_container_width=True
    )


# ==========================================
# GENERATE TRAVEL PLAN
# ==========================================

if generate:

    if not destination.strip():

        st.sidebar.error("Please enter a destination.")

    else:

        user_data = {
            "destination": destination.strip(),
            "days": int(days),
            "budget": float(budget),
            "travelers": int(travelers),
            "interests": ", ".join(interests),
            "travel_style": travel_style,
            "user_places": user_places,
            "user_restaurants": user_restaurants,
            "user_hotels": user_hotels,
            "email": ""
        }

        try:

            with st.spinner(
                "🤖 AI agents are preparing your travel plan..."
            ):

                result = app.invoke(user_data)

                st.session_state["travel_result"] = result

            st.success("Your travel plan is ready!")

        except Exception as e:

            st.error(f"Something went wrong: {str(e)}")


# ==========================================
# DISPLAY RESULTS
# ==========================================

if "travel_result" in st.session_state:

    result = st.session_state["travel_result"]

    st.divider()

    st.header(
        f"📍 Your Trip to {result['destination']}"
    )

    # Overview metrics

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Destination",
        result["destination"]
    )

    col2.metric(
        "Duration",
        f"{result['days']} Days"
    )

    col3.metric(
        "Travelers",
        result["travelers"]
    )

    col4.metric(
        "Budget",
        f"${result['budget']:,.0f}"
    )

    st.divider()

    # Results tabs

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
        [
            "📋 Overview",
            "📅 Itinerary",
            "💰 Budget",
            "🌤️ Weather",
            "⭐ Recommendations",
            "🚗 Travel Details"
        ]
    )

    with tab1:

        st.subheader("Final Travel Report")

        st.markdown(result.get("final_report", "No report available."))

    with tab2:

        st.subheader("Daily Itinerary")

        st.markdown(result.get("itinerary", "No itinerary available."))

    with tab3:

        st.subheader("Budget Planning")

        st.markdown(result.get("budget_plan", "No budget plan available."))

    with tab4:

        st.subheader("Weather Information")

        st.text(result.get("weather", "No weather information available."))

    with tab5:

        st.subheader("Travel Recommendations")

        st.markdown(result.get("recommendations", "No recommendations available."))

    with tab6:

        st.subheader("Attractions")

        st.markdown(result.get("places", "No attractions available."))

        st.subheader("Restaurants")

        st.markdown(result.get("restaurants", "No restaurants available."))

        st.subheader("Hotels")

        st.markdown(result.get("hotels", "No hotels available."))

        st.subheader("Transportation")

        st.markdown(result.get("transportation", "No transportation information available."))

        st.subheader("Currency")

        st.write(result.get("currency", "No currency information available."))

    # ==========================================
    # PDF DOWNLOAD
    # ==========================================

    st.divider()

    st.subheader("📄 Download Your Travel Report")

    pdf_path = result.get("pdf_file")

    if pdf_path and os.path.exists(pdf_path):

        with open(pdf_path, "rb") as pdf_file:

            st.download_button(
                label="📥 Download Travel Plan (PDF)",
                data=pdf_file.read(),
                file_name="AI_Travel_Planner_Report.pdf",
                mime="application/pdf",
                use_container_width=True
            )

    else:

        st.warning("PDF report is not available.")
