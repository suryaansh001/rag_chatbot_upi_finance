import streamlit as st
import os
import sqlite3
from datetime import datetime
import pandas as pd
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.messages import SystemMessage, HumanMessage
from enum import Enum
import re
import time

# =========================
# DATABASE FUNCTIONS
# =========================
def init_database():
    """Initialize the SQLite database and create leads table"""
    conn = sqlite3.connect('leads.db')
    cursor = conn.cursor()
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS leads (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            company TEXT NOT NULL,
            email TEXT NOT NULL,
            phone TEXT NOT NULL,
            website TEXT,
            gst TEXT NOT NULL,
            service_requirement TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    conn.commit()
    conn.close()

def save_lead_to_db(lead: dict):
    """Save lead data to the database"""
    conn = sqlite3.connect('leads.db')
    cursor = conn.cursor()
    
    cursor.execute('''
        INSERT INTO leads (name, company, email, phone, website, gst, service_requirement)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    ''', (
        lead.get("name", ""),
        lead.get("company", ""),
        lead.get("email", ""),
        lead.get("phone", ""),
        lead.get("website"),
        lead.get("gst", ""),
        lead.get("requirement", "")
    ))
    
    conn.commit()
    conn.close()

def get_all_leads():
    """Retrieve all leads from the database"""
    conn = sqlite3.connect('leads.db')
    df = pd.read_sql_query("SELECT * FROM leads ORDER BY created_at DESC", conn)
    conn.close()
    return df

# =========================
# ENV + LLM SETUP
# =========================
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    st.error("GROQ_API_KEY not set. Please add it to your .env file.")
    st.stop()

llm = ChatGroq(
    groq_api_key=GROQ_API_KEY,
    model="llama-3.1-8b-instant",
    temperature=0.4,
    max_tokens=300
)


# =========================
# LOAD SERVICES FROM FILE (RAG SOURCE)
# =========================
def load_services_context():
    try:
        with open("services.txt", "r") as f:
            return f.read()
    except FileNotFoundError:
        st.error("services.txt not found")
        st.stop()

SERVICES_CONTEXT = load_services_context()

# =========================
# FSM STATES
# =========================
class BotState(Enum):
    WELCOME = "WELCOME"
    ASK_FIRST_NAME = "ASK_FIRST_NAME"
    ASK_LAST_NAME = "ASK_LAST_NAME"
    ASK_INTENT = "ASK_INTENT"
    # Path 1: Know about services (RAG)
    INFO_MODE = "INFO_MODE"
    # Path 2: Connect with sales (Form)
    FORM_MODE = "FORM_MODE"
    # Common: Validation & SQL
    GENERATE_SQL = "GENERATE_SQL"
    END = "END"

# =========================
# REGEX VALIDATION
# =========================
EMAIL_REGEX = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
PHONE_REGEX = re.compile(r"^[6-9]\d{9}$")
GST_REGEX = re.compile(r"^\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")

# =========================
# SIMPLE RAG (SERVICES Q&A)
# =========================
def answer_service_question(question: str) -> str:
    """RAG-based service information Q&A"""
    system_prompt = """
You are a product information assistant for financial services company.
Answer ONLY using the given context.
If the answer is not present, say:
"Our sales team can clarify this in detail."
Keep answers under 120 words.
Do not ask questions.
"""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(
            content=f"Context:\n{SERVICES_CONTEXT}\n\nQuestion:\n{question}"
        )
    ]
    return llm.invoke(messages).content

def is_service_related_question(text: str) -> bool:
    """Check if user is asking about services"""
    triggers = [
        "service", "why", "what", "how", "explain", "difference", "features", "benefit",
        "do you", "does", "can you", "provide", "offer", "include", "have", "available",
        "financial", "accounting", "taxation", "compliance", "management", "assistance",
        "automated", "cash flow", "budgeting", "payroll", "gst", "income tax", "audits"
    ]
    return any(t in text.lower() for t in triggers)

# =========================
# DATABASE/SQL GENERATION
# =========================
def generate_insert_sql(lead: dict) -> str:
    """Generate SQL INSERT command for backend execution"""
    website_value = f"'{lead.get('website', '').replace('\'', '\'\'')}'" if lead.get("website") else "NULL"
    
    sql = f"""
INSERT INTO leads (name, company, email, phone, website, gst, service_requirement, created_at)
VALUES (
    '{lead.get("name", "").replace("'", "''")}',
    '{lead.get("company", "").replace("'", "''")}',
    '{lead.get("email", "").replace("'", "''")}',
    '{lead.get("phone", "").replace("'", "''")}',
    {website_value},
    '{lead.get("gst", "").replace("'", "''")}',
    '{lead.get("requirement", "").replace("'", "''")}',
    NOW()
);
"""
    return sql

# =========================
# FSM CORE LOGIC
# =========================
def handle_welcome(user_input):
    st.session_state.bot_state = BotState.ASK_FIRST_NAME.value
    return "👋 Welcome! May I know your name?"

def handle_ask_first_name(user_input):
    if user_input is None:
        return "Please enter your first name."
    lead = st.session_state.lead
    lead["first_name"] = user_input.strip()
    st.session_state.lead = lead
    st.session_state.bot_state = BotState.ASK_LAST_NAME.value
    print(f"DEBUG: Saved first name: {lead['first_name']}, Transitioning to ASK_LAST_NAME")
    return "Great! And your last name?"

def handle_ask_last_name(user_input):
    if user_input is None:
        return "Please enter your last name."
    lead = st.session_state.lead
    lead["last_name"] = user_input.strip()
    lead["name"] = f"{lead['first_name']} {lead['last_name']}"
    st.session_state.lead = lead
    st.session_state.bot_state = BotState.ASK_INTENT.value
    print(f"DEBUG: Saved full name: {lead['name']}, Transitioning to ASK_INTENT")
    return (
        f"Nice to meet you, {lead['name']}! 👋\n\n"
        "What would you like to do?\n\n"
        "1️⃣ **Know about our services** (Financial products & solutions)\n"
        "2️⃣ **Connect with our sales team** (We'll follow up with you)"
    )

def handle_ask_intent(user_input):
    if user_input is None:
        return "Please choose an option (1 or 2)."
    user_choice = user_input.strip().lower()
    
    if user_choice.startswith("1"):
        st.session_state.bot_state = BotState.INFO_MODE.value
        print(f"DEBUG: Transitioning to INFO_MODE")
        return (
            "📋 Great! Let me tell you about our services.\n\n"
            "**Our Financial Services include:**\n"
            "• Financial Assistance (Cash Flow, Accounting, Risk Assessment)\n"
            "• Advanced Financial Management (Budgeting, Payroll, etc.)\n"
            "• Taxation & Compliance (GST, Income Tax, Audits)\n\n"
            "Feel free to ask me anything about these services!"
        )
    else:
        st.session_state.bot_state = BotState.FORM_MODE.value
        print(f"DEBUG: Transitioning to FORM_MODE")
        return "Perfect! Let me collect your details so our team can follow up.\n\nPlease fill out the form below:"

def handle_info_mode(user_input):
    if user_input is None:
        return "Please ask a question about our services."
    if is_service_related_question(user_input):
        service_answer = answer_service_question(user_input)
        return service_answer
    else:
        lead = st.session_state.lead
        lead["requirement"] = user_input.strip()
        st.session_state.lead = lead
        st.session_state.bot_state = BotState.FORM_MODE.value
        print(f"DEBUG: Transitioning to FORM_MODE from INFO_MODE")
        return "Great! I'll connect you with our sales team.\n\nLet me collect your details.\n\nPlease fill out the form below:"

def handle_form_mode(user_input):
    """Handle the form mode - this is a UI-only handler that doesn't process text input"""
    # This handler is mainly for state management, the actual form is handled in the UI section
    return "Please fill out the form below:"

def handle_generate_sql(user_input):
    lead = st.session_state.lead
    
    # Save to database
    try:
        save_lead_to_db(lead)
        st.session_state.bot_state = BotState.END.value
        print(f"DEBUG: Lead saved to database, transitioning to END")
        return (
            "🚀 Perfect! Your details have been saved successfully.\n\n"
            "📋 **Submitting to our sales team...**\n\n"
            "Our team will contact you shortly with a personalized solution!"
        )
    except Exception as e:
        print(f"DEBUG: Database error: {e}")
        return "❌ Sorry, there was an error saving your details. Please try again."

def handle_end(user_input):
    return "Conversation ended. Thank you for your interest! 👋"

def next_bot_message(user_input=None):
    """Main FSM logic using state dispatch pattern"""
    state_value = st.session_state.bot_state
    
    # Debug logging
    print(f"DEBUG: Current state value: {state_value}, Type: {type(state_value)}, User input: {user_input}")

    # Convert string state to enum
    if isinstance(state_value, str):
        try:
            state = BotState(state_value)
        except ValueError:
            print(f"DEBUG: Invalid state value: {state_value}")
            return "Error: Invalid state. Please refresh the page."
    else:
        state = state_value

    # Define handlers inside function (ensures all functions are defined first)
    handlers = {
        BotState.WELCOME: handle_welcome,
        BotState.ASK_FIRST_NAME: handle_ask_first_name,
        BotState.ASK_LAST_NAME: handle_ask_last_name,
        BotState.ASK_INTENT: handle_ask_intent,
        BotState.INFO_MODE: handle_info_mode,
        BotState.FORM_MODE: handle_form_mode,
        BotState.GENERATE_SQL: handle_generate_sql,
        BotState.END: handle_end,
    }
    
    print(f"DEBUG: Converted state to enum: {state}")
    print(f"DEBUG: Current state in dict: {state in handlers}")

    # Get handler for current state
    handler = handlers.get(state)
    
    if handler:
        print(f"DEBUG: Handler found for {state}, calling handler")
        return handler(user_input)
    else:
        print(f"DEBUG: No handler found for state {state}")
        return "Error: Unknown state. Please refresh the page."

# =========================
# STREAMLIT UI
# =========================
st.set_page_config(page_title="Lead Management Bot", layout="wide")

# Initialize database
init_database()

# Sidebar for database access
with st.sidebar:
    st.header("📊 Database Access")
    
    if st.button("📋 View All Leads", use_container_width=True):
        st.session_state.show_leads = True
    else:
        st.session_state.show_leads = False
    
    if st.session_state.get("show_leads", False):
        st.subheader("📈 Lead Database")
        try:
            df = get_all_leads()
            if not df.empty:
                st.dataframe(df, use_container_width=True)
                st.info(f"Total leads: {len(df)}")
            else:
                st.info("No leads in database yet.")
        except Exception as e:
            st.error(f"Error loading database: {e}")

# Main chat interface
st.title("🤖 AI-Assisted Lead Management Bot")

if "bot_state" not in st.session_state:
    st.session_state.bot_state = BotState.WELCOME.value
    st.session_state.lead = {}
    st.session_state.chat = []
    st.session_state.sql_command = None

# Display chat history
for i, msg in enumerate(st.session_state.chat):
    is_latest_assistant = (msg["role"] == "assistant" and 
                          i == len(st.session_state.chat) - 1 and 
                          st.session_state.chat[-1]["role"] == "assistant")
    
    if is_latest_assistant:
        # Highlight the latest assistant message
        st.markdown("""
        <div style="background: linear-gradient(135deg, #e3f2fd 0%, #bbdefb 100%); 
                    padding: 15px; border-radius: 10px; margin: 10px 0; 
                    border-left: 4px solid #2196f3; box-shadow: 0 2px 4px rgba(0,0,0,0.1);">
        """, unsafe_allow_html=True)
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

# Start conversation on first load
if st.session_state.bot_state == BotState.WELCOME.value:
    bot_msg = next_bot_message()
    st.session_state.chat.append({"role": "assistant", "content": bot_msg})
    st.chat_message("assistant").markdown(bot_msg)

# Handle first name input
if st.session_state.bot_state == BotState.ASK_FIRST_NAME.value:
    st.divider()
    col1, col2 = st.columns(2)
    
    with col1:
        first_name = st.text_input("First Name", key="first_name_input")
    
    with col2:
        if st.button("Continue", use_container_width=True, type="primary"):
            if first_name.strip():
                bot_reply = next_bot_message(first_name.strip())
                st.session_state.chat.append({"role": "user", "content": f"First Name: {first_name}"})
                st.session_state.chat.append({"role": "assistant", "content": bot_reply})
                st.chat_message("user").markdown(f"First Name: {first_name}")
                st.chat_message("assistant").markdown(bot_reply)
                st.rerun()
            else:
                st.error("Please enter your first name.")

# Handle last name input
elif st.session_state.bot_state == BotState.ASK_LAST_NAME.value:
    st.divider()
    col1, col2 = st.columns(2)
    
    with col1:
        last_name = st.text_input("Last Name", key="last_name_input")
    
    with col2:
        if st.button("Continue", use_container_width=True, type="primary"):
            if last_name.strip():
                bot_reply = next_bot_message(last_name.strip())
                st.session_state.chat.append({"role": "user", "content": f"Last Name: {last_name}"})
                st.session_state.chat.append({"role": "assistant", "content": bot_reply})
                st.chat_message("user").markdown(f"Last Name: {last_name}")
                st.chat_message("assistant").markdown(bot_reply)
                st.rerun()
            else:
                st.error("Please enter your last name.")

# Handle button interactions for ASK_INTENT state
elif st.session_state.bot_state == BotState.ASK_INTENT.value:
    st.divider()
    
    # Enhanced options header
    st.markdown("""
    <div style="text-align: center; margin-bottom: 20px;">
        <h4 style="color: #2c3e50;">What would you like to do?</h4>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div style="background: linear-gradient(135deg, #74b9ff 0%, #0984e3 100%); 
                    padding: 25px; border-radius: 12px; text-align: center; margin-bottom: 15px;
                    box-shadow: 0 4px 6px rgba(0,0,0,0.1);">
            <h3 style="color: white; margin: 0;">📋</h3>
            <h5 style="color: white; margin: 10px 0;">Know About Services</h5>
            <p style="color: white; margin: 0; opacity: 0.9; font-size: 14px;">
                Learn about our financial products & solutions
            </p>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Explore Services 📋", use_container_width=True, type="primary"):
            # Simulate user choosing option 1
            bot_reply = next_bot_message("1")
            st.session_state.chat.append({"role": "user", "content": "1️⃣ Know about our services"})
            st.session_state.chat.append({"role": "assistant", "content": bot_reply})
            st.chat_message("user").markdown("1️⃣ Know about our services")
            st.chat_message("assistant").markdown(bot_reply)
            st.rerun()
    
    with col2:
        st.markdown("""
        <div style="background: linear-gradient(135deg, #00b894 0%, #00cec9 100%); 
                    padding: 25px; border-radius: 12px; text-align: center; margin-bottom: 15px;
                    box-shadow: 0 4px 6px rgba(0,0,0,0.1);">
            <h3 style="color: white; margin: 0;">🤝</h3>
            <h5 style="color: white; margin: 10px 0;">Connect with Sales</h5>
            <p style="color: white; margin: 0; opacity: 0.9; font-size: 14px;">
                Get personalized assistance from our experts
            </p>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Connect with Sales 🤝", use_container_width=True, type="primary"):
            # Simulate user choosing option 2
            bot_reply = next_bot_message("2")
            st.session_state.chat.append({"role": "user", "content": "2️⃣ Connect with our sales team"})
            st.session_state.chat.append({"role": "assistant", "content": bot_reply})
            st.chat_message("user").markdown("2️⃣ Connect with our sales team")
            st.chat_message("assistant").markdown(bot_reply)
            st.rerun()

# Handle service selection buttons for INFO_MODE state
elif st.session_state.bot_state == BotState.INFO_MODE.value:
    st.divider()
    
    # Compact service options header
    st.markdown("""
    <div style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); 
                padding: 6px; border-radius: 4px; margin-bottom: 8px;">
        <h5 style="color: white; margin: 0; text-align: center; font-size: 14px;">
            💡 Quick Service Questions
        </h5>
    </div>
    """, unsafe_allow_html=True)
    
    # Compact button layout - smaller buttons in 4 columns
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        if st.button("💰 Financial", use_container_width=True, type="primary", help="Learn about Financial Assistance"):
            user_input = "What is Financial Assistance?"
            st.session_state.chat.append({"role": "user", "content": user_input})
            st.chat_message("user").markdown(user_input)
            bot_reply = next_bot_message(user_input)
            st.session_state.chat.append({"role": "assistant", "content": bot_reply})
            st.chat_message("assistant").markdown(bot_reply)
            st.rerun()
    
    with col2:
        if st.button("📊 Management", use_container_width=True, type="primary", help="Learn about Advanced Financial Management"):
            user_input = "What is Advanced Financial Management?"
            st.session_state.chat.append({"role": "user", "content": user_input})
            st.chat_message("user").markdown(user_input)
            bot_reply = next_bot_message(user_input)
            st.session_state.chat.append({"role": "assistant", "content": bot_reply})
            st.chat_message("assistant").markdown(bot_reply)
            st.rerun()
    
    with col3:
        if st.button("📋 Taxation", use_container_width=True, type="primary", help="Learn about Taxation & Compliance"):
            user_input = "What is Taxation & Compliance?"
            st.session_state.chat.append({"role": "user", "content": user_input})
            st.chat_message("user").markdown(user_input)
            bot_reply = next_bot_message(user_input)
            st.session_state.chat.append({"role": "assistant", "content": bot_reply})
            st.chat_message("assistant").markdown(bot_reply)
            st.rerun()
    
    with col4:
        if st.button("🤝 Sales", use_container_width=True, type="secondary", help="Connect with our sales team"):
            user_input = "I want to connect with sales team"
            st.session_state.chat.append({"role": "user", "content": user_input})
            st.chat_message("user").markdown(user_input)
            bot_reply = next_bot_message(user_input)
            st.session_state.chat.append({"role": "assistant", "content": bot_reply})
            st.chat_message("assistant").markdown(bot_reply)
            st.rerun()
    
    # Compact custom question section
    st.markdown("---")
    col1, col2 = st.columns([4, 1])
    
    with col1:
        custom_question = st.text_input("💬 Ask your own question...", key="custom_question_input", 
                                      label_visibility="collapsed", 
                                      placeholder="Type your question here...")
    
    with col2:
        if st.button("Ask", use_container_width=True, type="primary"):
            if custom_question.strip():
                st.session_state.chat.append({"role": "user", "content": custom_question})
                st.chat_message("user").markdown(custom_question)
                bot_reply = next_bot_message(custom_question)
                st.session_state.chat.append({"role": "assistant", "content": bot_reply})
                st.chat_message("assistant").markdown(bot_reply)
                st.rerun()
            else:
                st.error("Please enter a question.")
        
        st.markdown('</div>', unsafe_allow_html=True)

# Handle form input for FORM_MODE state
elif st.session_state.bot_state == BotState.FORM_MODE.value:
    st.divider()
    
    # Enhanced form header
    st.markdown("""
    <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                padding: 20px; border-radius: 10px; margin-bottom: 20px;">
        <h3 style="color: white; margin: 0; text-align: center;">
            📝 Contact Information Form
        </h3>
        <p style="color: white; margin: 5px 0 0 0; text-align: center; opacity: 0.9;">
            Please fill in your details below
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Form layout with better styling
    with st.container():
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**🏢 Company Details**")
            company = st.text_input("Company Name *", key="company_input", 
                                  value=st.session_state.lead.get("company", ""),
                                  help="Enter your company name")
            email = st.text_input("Email Address *", key="email_input", 
                                value=st.session_state.lead.get("email", ""),
                                help="Enter a valid email address")
            phone = st.text_input("Mobile Number *", key="phone_input", 
                                value=st.session_state.lead.get("phone", ""),
                                help="10-digit mobile number starting with 6-9")
        
        with col2:
            st.markdown("**📋 Additional Information**")
            website = st.text_input("Website (Optional)", key="website_input", 
                                  value=st.session_state.lead.get("website", ""),
                                  help="Your company website URL")
            gst = st.text_input("GST Number *", key="gst_input", 
                              value=st.session_state.lead.get("gst", ""),
                              help="15-character GST number")
            
            st.markdown("**💬 Service Requirements**")
            requirement = st.text_area("Tell us about your needs", key="requirement_input", 
                                     value=st.session_state.lead.get("requirement", ""), 
                                     height=100,
                                     help="Describe your financial service requirements")
    
    st.divider()
    
    # Enhanced submit button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("🚀 Submit & Connect with Sales", use_container_width=True, type="primary"):
            # Validate all required fields
            errors = []
            
            if not company.strip():
                errors.append("Company name is required")
            if not EMAIL_REGEX.match(email.strip()):
                errors.append("Valid email address is required")
            if not PHONE_REGEX.match(phone.strip()):
                errors.append("Valid mobile number is required (10 digits, starting with 6-9)")
            if not GST_REGEX.match(gst.strip()):
                errors.append("Valid GST number is required (15 alphanumeric characters)")
            
            if errors:
                st.error("❌ Please correct the following errors:")
                for error in errors:
                    st.error(f"• {error}")
            else:
                # Save all data
                lead = st.session_state.lead
                lead["company"] = company.strip()
                lead["email"] = email.strip()
                lead["phone"] = phone.strip()
                lead["website"] = website.strip() if website.strip() else None
                lead["gst"] = gst.strip()
                lead["requirement"] = requirement.strip()
                st.session_state.lead = lead
                
                # Transition to SQL generation
                st.session_state.bot_state = BotState.GENERATE_SQL.value
                st.success("✅ Form submitted successfully!")
                
                # Add to chat and rerun
                bot_reply = next_bot_message("form_submitted")
                st.session_state.chat.append({"role": "user", "content": "Form submitted with all details"})
                st.session_state.chat.append({"role": "assistant", "content": bot_reply})
                st.chat_message("user").markdown("Form submitted with all details")
                st.chat_message("assistant").markdown(bot_reply)
                st.rerun()

# Regular text input for other states
if st.session_state.bot_state not in [BotState.ASK_INTENT.value, BotState.INFO_MODE.value, BotState.FORM_MODE.value]:
    if user_input := st.chat_input("Type here..."):
        st.session_state.chat.append({"role": "user", "content": user_input})
        st.chat_message("user").markdown(user_input)

        bot_reply = next_bot_message(user_input)
        st.session_state.chat.append({"role": "assistant", "content": bot_reply})
        st.chat_message("assistant").markdown(bot_reply)
