# ✈️ AI Travel Planner – Multi-Agent AI System

An AI-powered travel planning application that uses **LangGraph, LLMs, and multiple specialized agents** to generate personalized travel plans based on user preferences, destination, budget, and travel duration.

The application integrates real-world APIs to retrieve travel information and generates a complete itinerary with budget recommendations and a downloadable PDF report.

## 🚀 Features

- **Multi-Agent Architecture:** Specialized agents collaborate through a LangGraph workflow to handle different travel-planning tasks.
- **AI-Powered Planning:** Uses Qwen2.5-1.5B-Instruct to generate personalized recommendations, budgets, itineraries, and travel reports.
- **Location & Weather:** Retrieves destination coordinates and weather forecasts.
- **Attractions & Recommendations:** Finds nearby attractions, restaurants, and hotels.
- **Currency Conversion:** Retrieves exchange rates based on the destination country.
- **Transportation:** Estimates driving distances and travel durations.
- **Budget Planning:** Generates budget distributions based on the user's preferences.
- **PDF Generation:** Creates downloadable travel reports.
- **Interactive Interface:** Provides a user-friendly Streamlit application.

## 🧠 Multi-Agent Workflow

The system uses LangGraph to organize specialized agents into a sequential workflow:

1. Planner Agent – Processes user travel preferences.
2. Location Agent – Identifies destination coordinates.
3. Weather Agent – Retrieves weather information.
4. Places Agent – Finds tourist attractions.
5. Restaurant Agent – Retrieves restaurant recommendations.
6. Hotel Agent – Finds accommodation options.
7. Currency Agent – Retrieves exchange rates.
8. Transportation Agent – Calculates distances and travel durations.
9. Recommendation Agent – Organizes personalized recommendations.
10. Budget Agent – Generates a travel budget plan using an LLM.
11. Itinerary Agent – Creates a day-by-day travel schedule using an LLM.
12. Report Agent – Generates the final travel report using an LLM.
13. PDF Generator – Creates the downloadable PDF report.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core development |
| LangGraph | Agent workflow orchestration |
| Hugging Face Transformers | LLM integration |
| Qwen2.5-1.5B-Instruct | Text generation |
| Streamlit | Interactive web interface |
| Geoapify API | Attractions, restaurants, and hotels |
| Open-Meteo API | Weather and geocoding |
| ExchangeRate API | Currency conversion |
| OSRM API | Route and distance estimation |
| ReportLab | PDF report generation |

## 📁 Project Structure

```text
AI-Travel-Planner/
│
├── final_project.py       # Main application and agent workflow
├── requirements.txt       # Project dependencies
├── .env.example           # Environment variable template
├── .gitignore             # Files excluded from Git
└── README.md              # Project documentation
```

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/AI-Travel-Planner.git
cd AI-Travel-Planner
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows**
```bash
venv\Scripts\activate
```

**Linux / macOS**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API Keys

Create a `.env` file and add your Geoapify API key:

```env
GEOAPIFY_API_KEY=your_api_key_here
```

Make sure your API key is loaded through environment variables and never committed to GitHub.

### 5. Run the Application

```bash
streamlit run final_project.py
```

The application will open in your browser.

## 📊 Application Workflow

```text
User Preferences
       |
       v
   Planner Agent
       |
       v
  Location & Weather
       |
       v
 Attractions, Restaurants & Hotels
       |
       v
 Currency & Transportation
       |
       v
 Recommendations
       |
       v
 Budget Planning (LLM)
       |
       v
 Itinerary Generation (LLM)
       |
       v
 Final Travel Report (LLM)
       |
       v
 PDF Generation
       |
       v
 Streamlit Interface
```

## 🔮 Future Improvements

- Add map visualization for recommended locations.
- Introduce interactive itinerary editing.
- Improve budget validation and cost estimation.
- Add travel booking API integrations.
- Deploy the application to a cloud platform.

## 👨‍💻 Author

Gasser Ahmed Mohamed 

Developed as an AI project demonstrating practical applications of **LLMs, multi-agent systems, LangGraph, API integration, and Generative AI**.
