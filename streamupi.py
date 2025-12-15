import streamlit as st
import os
import sqlite3
from typing import Literal

# LangChain/LangGraph imports
from langchain.messages import AIMessage, SystemMessage, HumanMessage, ToolMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langchain_groq import ChatGroq
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from dotenv import load_dotenv
load_dotenv()
# --- Global Configurations ---
DB_NAME = "upi_demo.db"

# IMPORTANT: In a real Streamlit deployment, use st.secrets for API keys
# For local testing, ensure GROQ_API_KEY is set in your environment variables
# or replace with st.secrets["GROQ_API_KEY"] if deployed to Streamlit Cloud.


# Strictly require GROQ_API_KEY to be set in the environment
try:
    GROQ_API_KEY = os.environ["GROQ_API_KEY"]
except KeyError:
    st.error("GROQ_API_KEY not found. Please set it as an environment variable.")
    st.stop()

# --- Backend Component Re-initialization (cached for efficiency) ---

@st.cache_resource
def get_llm_model():
    """Initializes and caches the LLM model."""
    return ChatGroq(
        groq_api_key=GROQ_API_KEY,
        model="llama-3.1-8b-instant",
        temperature=0.7,
        max_tokens=1000,
    )

@st.cache_resource
def get_sql_database():
    """Initializes and caches the SQLDatabase object."""
    # Ensure the DB file exists, otherwise create it or handle gracefully
    if not os.path.exists(DB_NAME):
        st.error(f"Database file '{DB_NAME}' not found. Please ensure it exists in the same directory as the app.")
        st.stop()
    return SQLDatabase.from_uri(f"sqlite:///{DB_NAME}")

@st.cache_resource
def get_sql_toolkit(llm_model, _sql_db): # Changed sql_db to _sql_db
    """Initializes and caches the SQLDatabaseToolkit."""
    return SQLDatabaseToolkit(llm=llm_model, db=_sql_db) # Changed sql_db to _sql_db

@st.cache_resource
def get_upi_tools(toolkit):
    """Extracts and caches the tools from the toolkit."""
    return toolkit.get_tools()

# --- Initialize Core Components ---
model = get_llm_model()
db_upi = get_sql_database()
toolkit_upi = get_sql_toolkit(model, db_upi)
tools_upi = get_upi_tools(toolkit_upi)

# --- LangGraph Node Definitions (Copied from previous successful cells) ---

get_schema_tool_upi = next(tool for tool in tools_upi if tool.name == "sql_db_schema")
get_schema_node_upi = ToolNode([get_schema_tool_upi], name="get_schema_upi")

run_query_tool_upi = next(tool for tool in tools_upi if tool.name == "sql_db_query")
run_query_node_upi = ToolNode([run_query_tool_upi], name="run_query_upi")

def list_tables_upi(state: MessagesState):
    list_tables_tool = next(tool for tool in tools_upi if tool.name == "sql_db_list_tables")
    tables_content = list_tables_tool.invoke({})
    response = AIMessage(f"Available tables: {tables_content}")
    return {"messages": [response]}

def call_get_schema_upi(state: MessagesState):
    last_message = state["messages"][-1]
    tables_content = last_message.content
    if "Available tables: " in tables_content:
        table_names_str = tables_content.split("Available tables: ")[1].strip()
        table_names_list = [name.strip() for name in table_names_str.split(',') if name.strip()]
    else:
        raise ValueError("Could not parse table names from message content.")

    schema_tool_args = {"table_names": ", ".join(table_names_list)}
    tool_call = {
        "name": get_schema_tool_upi.name,
        "args": schema_tool_args,
        "id": "schema_call_id_upi",
        "type": "tool_call",
    }
    tool_call_message = AIMessage(content="", tool_calls=[tool_call])
    return {"messages": [tool_call_message]}

def get_generate_query_system_prompt_upi(current_user: str) -> str:
    """Generate a system prompt that includes the current user context."""
    return f"""
You are an agent designed to interact with a SQL database.
Given an input question, create a syntactically correct {db_upi.dialect} query to run.
Unless the user specifies a specific number of examples they wish to obtain, always limit your
query to at most 5 results.

CURRENT USER: {current_user}

The main tables available are `users` and `transactions`.

`users` table columns:
- `user_id` (TEXT, PRIMARY KEY)
- `user_name` (TEXT)
- `autopay_enabled` (BOOLEAN)
- `autopay_limit` (REAL)

`transactions` table columns:
- `txn_id` (TEXT, PRIMARY KEY)
- `user_id` (TEXT, FOREIGN KEY to users)
- `counterparty` (TEXT)
- `txn_type` (TEXT) - Values can include: "credit", "debit", "transfer", "payment", etc.
- `amount` (REAL) - Transaction amount in numeric format
- `mode_of_payment` (TEXT) - Values can include: "UPI", "Card", "Bank Transfer", "Wallet", etc.
- `status` (TEXT) - Values: "completed", "pending", "failed", "cancelled", etc.

DATA EXAMPLES:
- A credit transaction: txn_type = 'credit', amount = 5000
- A debit transaction: txn_type = 'debit', amount = 1500
- When filtering by type, use: WHERE txn_type = 'credit' or WHERE txn_type = 'debit'

For aggregate queries (count, sum, avg):
- Use: SELECT COUNT(*) as count, SUM(amount) as total, txn_type FROM transactions GROUP BY txn_type
- Use: SELECT txn_type, COUNT(*) as count, SUM(amount) as total_amount FROM transactions GROUP BY txn_type

For displaying results in table format:
- Include relevant columns: txn_id, user_name, txn_type, amount, mode_of_payment, status, date
- Use INNER JOIN with users table to get user_name: SELECT t.*, u.user_name FROM transactions t INNER JOIN users u ON t.user_id = u.user_id

You can generate SELECT queries for ANY data in these tables.
When the user asks about "my", "me", "I", or refers to their own data, you may optionally filter by WHERE user_name = '{current_user}'.
However, you can also run queries for all users, aggregated data, or specific users as requested.

You can order the results by a relevant column to return the most interesting examples in the database.
Never query for all the columns from a specific table, only ask for the relevant columns given the question.

IMPORTANT: Only return the SQL query string. Do not include any other text, explanation, or markdown formatting.

DO NOT make any DML statements (INSERT, UPDATE, DELETE, DROP etc.) to the database.
Only SELECT (read) queries are allowed.
"""

def generate_sql_query_text_upi(state: MessagesState, current_user: str = None):
    if current_user:
        prompt = get_generate_query_system_prompt_upi(current_user)
    else:
        prompt = get_generate_query_system_prompt_upi("Unknown User")
    system_message = SystemMessage(content=prompt)
    user_question_message = next(msg for msg in reversed(state["messages"]) if isinstance(msg, HumanMessage))

    schema_message = None
    for msg in reversed(state["messages"]):
        if isinstance(msg, ToolMessage) and msg.name == "sql_db_schema":
            schema_message = msg
            break
    # If schema message is unexpectedly missing after state changes, handle it gracefully
    messages_for_llm = [
        system_message,
        schema_message, # Can be None if warning triggered
        user_question_message
    ]
    response = model.invoke([msg for msg in messages_for_llm if msg is not None]) # Filter out None
    return {"messages": [response]}

def wrap_sql_query_in_tool_call_upi(state: MessagesState):
    last_message = state["messages"][-1]
    sql_query = last_message.content

    tool_call = {
        "name": run_query_tool_upi.name,
        "args": {"query": sql_query},
        "id": "sql_query_call_id_upi",
        "type": "tool_call",
    }
    tool_call_message = AIMessage(content="", tool_calls=[tool_call])
    return {"messages": [tool_call_message]}

check_query_system_prompt_upi = """
You are a SQL expert with a strong attention to detail.
Double check the {dialect} query for common mistakes, including:
- Using NOT IN with NULL values
- Using UNION when UNION ALL should have been used
- Using BETWEEN for exclusive ranges
- Data type mismatch in predicates
- Properly quoting identifiers
- Using the correct number of arguments for functions
- Casting to the correct data type
- Using the proper columns for joins

Focus on the `users` and `transactions` tables and their columns in `upi_demo.db`.

IMPORTANT: Ensure the query is a SELECT statement only. Do NOT allow INSERT, UPDATE, DELETE, or DROP statements.

If there are any of the above mistakes or if the query is not a SELECT statement, rewrite it or reject it.
If the query is correct, just reproduce the original query.

Only return the SQL query string, do not include any other text, explanation, or markdown formatting.
""".format(dialect=db_upi.dialect)

def check_query_upi(state: MessagesState):
    system_message = SystemMessage(content=check_query_system_prompt_upi)
    last_message_tool_calls = state["messages"][-1].tool_calls
    if last_message_tool_calls and last_message_tool_calls[0]['name'] == run_query_tool_upi.name:
        generated_sql_query = last_message_tool_calls[0]["args"]["query"]
    else:
        raise ValueError("Unexpected message format in check_query_upi: no run_query_tool call found.")

    user_message = HumanMessage(content=generated_sql_query)

    response_llm = model.invoke([system_message, user_message])
    checked_sql_text = response_llm.content

    return {"messages": [AIMessage(content=checked_sql_text)]}

def re_wrap_checked_query_upi(state: MessagesState):
    last_message = state["messages"][-1]
    checked_sql_query = last_message.content

    tool_call = {
        "name": run_query_tool_upi.name,
        "args": {"query": checked_sql_query},
        "id": "re_checked_sql_query_call_id_upi",
        "type": "tool_call",
    }
    tool_call_message = AIMessage(content="", tool_calls=[tool_call])
    return {"messages": [tool_call_message]}

def should_continue_upi(state: MessagesState) -> Literal[END, "check_query_upi"]:
    messages = state["messages"]
    last_message = messages[-1]
    if last_message.tool_calls and last_message.tool_calls[0]['name'] == run_query_tool_upi.name:
        return "check_query_upi"
    else:
        return END

# --- LangGraph Agent Definition (cached) ---
@st.cache_resource
def get_upi_agent():
    """Builds and caches the LangGraph agent for UPI data."""
    def generate_sql_query_text_upi_wrapper(state: MessagesState):
        current_user = st.session_state.get("current_user", "Unknown User")
        return generate_sql_query_text_upi(state, current_user)
    
    builder_upi = StateGraph(MessagesState)
    builder_upi.add_node("list_tables_upi", list_tables_upi)
    builder_upi.add_node("call_get_schema_upi", call_get_schema_upi)
    builder_upi.add_node("get_schema_upi", get_schema_node_upi)
    builder_upi.add_node("generate_sql_query_text_upi", generate_sql_query_text_upi_wrapper)
    builder_upi.add_node("wrap_sql_query_in_tool_call_upi", wrap_sql_query_in_tool_call_upi)
    builder_upi.add_node("check_query_upi", check_query_upi)
    builder_upi.add_node("re_wrap_checked_query_upi", re_wrap_checked_query_upi)
    builder_upi.add_node("run_query_upi", run_query_node_upi)

    builder_upi.add_edge(START, "list_tables_upi")
    builder_upi.add_edge("list_tables_upi", "call_get_schema_upi")
    builder_upi.add_edge("call_get_schema_upi", "get_schema_upi")
    builder_upi.add_edge("get_schema_upi", "generate_sql_query_text_upi")
    builder_upi.add_edge("generate_sql_query_text_upi", "wrap_sql_query_in_tool_call_upi")

    builder_upi.add_conditional_edges(
        "wrap_sql_query_in_tool_call_upi",
        should_continue_upi,
    )

    builder_upi.add_edge("check_query_upi", "re_wrap_checked_query_upi")
    builder_upi.add_edge("re_wrap_checked_query_upi", "run_query_upi")
    builder_upi.add_edge("run_query_upi", END)

    return builder_upi.compile()

agent_upi = get_upi_agent()

# --- Human-Friendly Answer Function (Copied from previous successful cell) ---
def human_friendly_answer_upi(query: str, sql_result: str, user_name: str) -> str:
    system_message_content = f"""
You are a helpful assistant. Based on the following user query and SQL query result, provide a concise, human-friendly answer.

User: {user_name}

Privacy Rules:
- If the query was about '{user_name}'s own data, you can provide specific details.
- If the query was about other users' data, you must generalize or aggregate information and politely decline to share specific personal details. Do not mention other users by name or specific attributes if it could identify them.
- Always prioritize privacy.

User Query: {query}
SQL Result: {sql_result}

Provide the answer in natural language, suitable for the user.
"""
    messages = [
        SystemMessage(content=system_message_content),
        HumanMessage(content=f"Please provide a human-friendly answer for the query: '{query}' based on the SQL result: '{sql_result}'.")
    ]
    response = model.invoke(messages)
    return response.content

# --- Streamlit UI and Chat Logic ---

st.set_page_config(page_title="UPI Chatbot", layout="wide")
st.title("Secure UPI Transaction Chatbot")

# Sidebar for user selection
st.sidebar.header("Select User")
# For a real app, you might fetch user names from the 'users' table
sample_users = ["Aarav", "Neha", "Rohan", "Priya", "Kunal"]
selected_user_name = st.sidebar.selectbox("Chat as:", sample_users, index=0)

# Store selected user in session state so it's accessible to all functions
st.session_state.current_user = selected_user_name

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages from history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# React to user input
if prompt := st.chat_input("Ask me about UPI transactions..."):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.spinner("Thinking..."):
        # Prepare initial messages for the LangGraph agent
        initial_messages = [
            SystemMessage(content=f"Current user: {selected_user_name}"),
            HumanMessage(content=prompt)
        ]

        # Invoke the agent_upi
        final_output = None
        for step in agent_upi.stream(
            {"messages": initial_messages},
            stream_mode="values",
        ):
            # Capture the last message from the agent's stream
            if step.get("messages"):
                final_output = step

        raw_sql_result = None
        if final_output and final_output.get("messages"):
            last_agent_message = final_output["messages"][-1]
            if isinstance(last_agent_message, ToolMessage) and last_agent_message.name == run_query_tool_upi.name:
                raw_sql_result = last_agent_message.content
            elif isinstance(last_agent_message, AIMessage):
                # If the agent responds directly without a tool call (e.g., if it can't form a query)
                raw_sql_result = last_agent_message.content
            else:
                raw_sql_result = str(last_agent_message) # Fallback to string representation

        if raw_sql_result:
            # Generate human-friendly answer
            human_answer = human_friendly_answer_upi(prompt, raw_sql_result, selected_user_name)
            with st.chat_message("assistant"):
                st.markdown(human_answer)
            st.session_state.messages.append({"role": "assistant", "content": human_answer})
        else:
            error_message = "I couldn't process your request. Please try again."
            with st.chat_message("assistant"):
                st.markdown(error_message)
            st.session_state.messages.append({"role": "assistant", "content": error_message})
