# app.py
from dotenv import load_dotenv
load_dotenv()

import os
import time
import streamlit as st
from crewai import Agent, Task, Crew
import google.generativeai as genai

# ----------------------------
# Gemini configuration
# ----------------------------
GEMINI_KEY = os.getenv("GEMINI_API_KEY") or (st.secrets.get("GEMINI_API_KEY") if "GEMINI_API_KEY" in st.secrets else None)
if GEMINI_KEY:
    genai.configure(api_key=GEMINI_KEY)

# ----------------------------
# Streamlit page + styles
# ----------------------------
st.set_page_config(page_title="✨ AI Beauty — Multi-Agent Skin Care", layout="wide", initial_sidebar_state="expanded")

st.markdown(
    """
    <style>
      .card {
        background: linear-gradient(180deg, #ffffff 0%, #f7f8fb 100%);
        border-radius: 16px;
        padding: 18px;
        box-shadow: 0 6px 18px rgba(20,30,80,0.08);
        transition: transform .18s ease;
      }
      .card:hover { transform: translateY(-6px); }
      .muted { color: #6b7280; }
      .small { font-size: 13px; color: #9ca3af; }
      .hero { background: linear-gradient(90deg,#fdf2f8,#eef2ff); padding:18px; border-radius:12px; }
      .two-col { display:flex; gap:16px; }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class='hero'>
      <h1>✨ AI Beauty — Personalized Skin Care</h1>
      <div class='muted'>Minimal routine (Facewash · Moisturizer · Sunscreen) · Safe suggestions · Gemini-powered</div>
    </div>
    """,
    unsafe_allow_html=True
)
st.write("")

# ----------------------------
# Input form
# ----------------------------
col1, col2 = st.columns([1, 1.1])

with col1:
    with st.form("profile_form", clear_on_submit=False):
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("### 🧾 Tell us about yourself")

        skin_type = st.selectbox("Skin type", ["Oily", "Dry", "Combination", "Normal", "Sensitive"])
        age = st.number_input("Age", min_value=10, max_value=100, value=28)
        gender = st.selectbox("Gender", ["Female", "Male", "Other", "Prefer not to say"])
        allergies = st.text_input("Any known allergies? (comma-separated)", placeholder="fragrance, aloe, niacinamide")
        tone_pref = st.selectbox("Tone style for output", ["Friendly & short", "Detailed & clinical", "Casual & actionable"])
        
        submitted = st.form_submit_button("Generate Personalized Routine", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    if not GEMINI_KEY:
        st.warning("Gemini API key not found.")
    else:
        st.success("Gemini key found — ready to generate.")

with col2:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("### 🔍 Preview & Tips")
    st.markdown("""
    - Input accurate allergies.  
    - Choose short or detailed tone.  
    - Informational only — not medical advice.
    """)
    st.markdown("</div>", unsafe_allow_html=True)

# ----------------------------
# Product DB
# ----------------------------
PRODUCT_DB = {
    "facewash": {
        "Oily": {"label": "Gentle Gel Cleanser (non-comedogenic)", "ingredients": ["salicylic acid", "niacinamide"], "notes": "Removes excess oil without over-stripping."},
        "Dry": {"label": "Cream Cleanser", "ingredients": ["glycerin", "ceramides"], "notes": "Hydrating and gentle."},
        "Combination": {"label": "Balanced Foam Cleanser", "ingredients": ["niacinamide", "glycerin"], "notes": "Balances oil and hydration."},
        "Normal": {"label": "Gentle Daily Cleanser", "ingredients": ["glycerin"], "notes": "Mild and suitable for daily use."},
        "Sensitive": {"label": "Fragrance-free Cream Cleanser", "ingredients": ["glycerin", "ceramides"], "notes": "Low-irritant formula."},
    },
    "moisturizer": {
        "Oily": {"label": "Oil-free Lightweight Moisturizer", "ingredients": ["hyaluronic acid", "niacinamide"], "notes": "Light hydration."},
        "Dry": {"label": "Rich Cream Moisturizer with Ceramides", "ingredients": ["ceramides", "shea butter"], "notes": "Deep hydration."},
        "Combination": {"label": "Gel-Cream Moisturizer", "ingredients": ["hyaluronic acid", "glycerin"], "notes": "Hydrates without heaviness."},
        "Normal": {"label": "Balanced Moisturizer", "ingredients": ["glycerin", "niacinamide"], "notes": "Daily hydration."},
        "Sensitive": {"label": "Soothing Moisturizer (fragrance-free)", "ingredients": ["panthenol", "ceramides"], "notes": "Calms skin."},
    },
    "sunscreen": {
        "default": {"label": "Broad-spectrum SPF 30-50 (fragrance-free)", "ingredients": ["zinc oxide", "titanium dioxide"], "notes": "Daily protection."}
    }
}

# ----------------------------
# Allergy check
# ----------------------------
ALLERGEN_KEYWORDS = {
    "fragrance": ["fragrance", "parfum"],
    "aloe": ["aloe", "aloe vera"],
    "niacinamide": ["niacinamide"],
    "salicylic": ["salicylic"],
    "shea": ["shea"],
    "sulfate": ["sulfate", "sls"],
    "retinol": ["retinol"],
}

def allergy_matches(allergy_text: str, ingredient_list: list) -> bool:
    if not allergy_text:
        return False
    
    text = allergy_text.lower()

    for key, triggers in ALLERGEN_KEYWORDS.items():
        if key in text:
            for trig in triggers:
                for ing in ingredient_list:
                    if trig in ing.lower():
                        return True

    for ing in ingredient_list:
        if ing.lower() in text:
            return True

    return False

# ----------------------------
# Agents
# ----------------------------
AGENT_MODEL = "gemini/gemini-2.0-flash"

# ----------------------------------------------------
# AGENT 1 — Skin Profile Analyzer
# ROLE: Understand the user's skin characteristics.
# GOAL: Analyze skin type, age, gender, and allergies.
# DEFINITION: Dermatology-style evaluator that generates key skin needs
#             and cautions to support the routine building.
# ----------------------------------------------------
skin_profile_agent = Agent(
    role="Skin Profile Analyzer",
    goal="Analyze skin type, age, allergies.",
    backstory="Dermatology-informed analyst.",
    llm=AGENT_MODEL,
)

# ----------------------------------------------------
# AGENT 2 — Routine Generator
# ROLE: Build a structured skincare routine.
# GOAL: Produce a clean 3-step AM/PM skincare routine.
# DEFINITION: Converts skin analysis into actionable skincare steps using
#             Facewash, Moisturizer, and Sunscreen categories.
# ----------------------------------------------------
routine_agent = Agent(
    role="Routine Generator",
    goal="Create minimal AM/PM routine.",
    backstory="Designs simple routines.",
    llm=AGENT_MODEL,
)

# ----------------------------------------------------
# AGENT 3 — Ingredient Safety Checker
# ROLE: Detect allergy-triggering or high-risk ingredients.
# GOAL: Cross-check user's allergies with ingredients and warn.
# DEFINITION: Ensures that the suggested skincare avoids harmful or irritating components.
# ----------------------------------------------------
safety_agent = Agent(
    role="Ingredient Safety Checker",
    goal="Identify allergy conflicts.",
    backstory="Ingredient safety reviewer.",
    llm=AGENT_MODEL,
)

# ----------------------------------------------------
# AGENT 4 — Product Suggestion Agent
# ROLE: Recommend simple product types.
# GOAL: Suggest 3 product categories for facewash, moisturizer, sunscreen.
# DEFINITION: Works as a lightweight product curator—no branding, only category-level suggestions.
# ----------------------------------------------------
product_agent = Agent(
    role="Product Suggestion Agent",
    goal="Suggest 3 simple product types.",
    backstory="Product curator.",
    llm=AGENT_MODEL,
)

# ----------------------------
# Prompt builder (UPDATED)
# ----------------------------
def build_prompts(profile: dict, tone: str):
    base = (
        f"User profile:\n- Skin type: {profile['skin_type']}\n"
        f"- Age: {profile['age']}\n- Gender: {profile['gender']}\n"
        f"- Allergies: {profile['allergies']}\n\n"
    )

    tone_map = {
        "Friendly & short": "Write short friendly points.",
        "Detailed & clinical": "Write a detailed dermatology-style explanation.",
        "Casual & actionable": "Write simple actionable steps."
    }
    tone_instr = tone_map.get(tone, "")

    skincare_structure = """
Return the output ONLY in the following structure:

# Personalized Skin-Care Routine

## 🧴 1. Facewash Recommendation
- Type (Gel / Cream / Foam)
- Why it suits the user
- How to use

## 💧 2. Moisturizer Recommendation
- Type (Gel / Cream / Oil-free)
- Why it suits the user
- How to use

## ☀️ 3. Sunscreen Recommendation
- SPF
- PA Rating
- Water Resistance
- How much to apply

## ✨ Additional Tips
### Lifestyle Suggestions
### Foods to Include
### Ingredients to Avoid (based on allergy)
### Do's & Don’ts
"""

    p_profile = base + "Analyze skin needs + cautions to support the routine structure. " + tone_instr
    p_routine = base + "Generate the full skincare routine strictly in this structure: " + skincare_structure + tone_instr
    p_safety = base + "Identify ingredients to avoid and add them to the structure." + tone_instr
    p_product = base + "Suggest 3 product types for facewash, moisturizer, and sunscreen." + tone_instr

    return p_profile, p_routine, p_safety, p_product

# ----------------------------
# CREW RUN
# ----------------------------
def run_multi_agent(profile: dict, tone: str):
    if not GEMINI_KEY:
        raise RuntimeError("Gemini API key missing.")

    p_profile, p_routine, p_safety, p_product = build_prompts(profile, tone)

    t1 = Task(description=p_profile, agent=skin_profile_agent, expected_output="3 needs + 3 cautions")
    t2 = Task(description=p_routine, agent=routine_agent, expected_output="Full skincare routine")
    t3 = Task(description=p_safety, agent=safety_agent, expected_output="Safety + warnings")
    t4 = Task(description=p_product, agent=product_agent, expected_output="Product suggestions")

    crew = Crew(
        agents=[skin_profile_agent, routine_agent, safety_agent, product_agent],
        tasks=[t1, t2, t3, t4]
    )

    result = crew.kickoff()
    return result

# ----------------------------
# Trigger
# ----------------------------
if submitted:
    profile = {
        "skin_type": skin_type,
        "age": age,
        "gender": gender,
        "allergies": allergies or "None",
    }

    try:
        with st.spinner("Generating routine using Gemini + CrewAI..."):
            local_recs = {
                "facewash": PRODUCT_DB["facewash"].get(skin_type),
                "moisturizer": PRODUCT_DB["moisturizer"].get(skin_type),
                "sunscreen": PRODUCT_DB["sunscreen"]["default"],
            }

            agent_output = run_multi_agent(profile, tone_pref)

        st.markdown("<div class='two-col'>", unsafe_allow_html=True)

        st.markdown("<div class='card' style='flex:1'>", unsafe_allow_html=True)
        st.markdown("### ✨ Personalized Routine Output")

        if hasattr(agent_output, "raw"):
            clean_text = agent_output.raw
        elif hasattr(agent_output, "final_output"):
            clean_text = agent_output.final_output
        else:
            clean_text = str(agent_output)

        st.markdown(clean_text)

        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div style='width:340px'>", unsafe_allow_html=True)
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("### 🧴 Quick Picks")
        for k, v in local_recs.items():
            st.markdown(f"**{k.capitalize()}**")
            st.markdown(f"- {v['label']}")
            st.markdown(f"- Key: {', '.join(v.get('ingredients', []))}")
            st.markdown(f"- {v.get('notes')}")
            st.write("")
        st.markdown("</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    except Exception as e:
        st.error(f"Generation failed: {e}")

st.markdown(
    """
    ---
    <div class='small'>Disclaimer: Informational only.</div>
    """,
    unsafe_allow_html=True
)