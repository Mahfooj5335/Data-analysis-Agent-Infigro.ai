import psycopg2
from langchain_community.utilities.sql_database import SQLDatabase
from sqlalchemy import create_engine
from dotenv import load_dotenv
import os
import json
from dotenv import load_dotenv
import getpass
from dataclasses import dataclass


def get_engine_for_postgres_db():
    """Create engine for PostgreSQL database connection."""
    # Use the same connection string as in Postgre_data_retriev.py
    db_url = os.getenv("POSTGRES_DB_URL", "postgresql://postgres:Mahfooj%405335@localhost:5432/postgres")
    
    # Create SQLAlchemy engine
    engine = create_engine(db_url)
    
    return engine

# Create engine and database connection
engine = get_engine_for_postgres_db()
db = SQLDatabase(engine)

load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")


if not os.environ.get("OPENAI_API_KEY"):
  os.environ["OPENAI_API_KEY"] = getpass.getpass("Enter API key for OpenAI: ")

from langchain.chat_models import init_chat_model

llm = init_chat_model("gpt-4.1-mini", model_provider="openai" ,temperature=0)

from langchain_community.agent_toolkits.sql.toolkit import SQLDatabaseToolkit

toolkit = SQLDatabaseToolkit(db=db, llm=llm)

toolkit.get_tools()

from langchain_community.tools.sql_database.tool import (
    InfoSQLDatabaseTool,
    ListSQLDatabaseTool,
    QuerySQLCheckerTool,
    QuerySQLDatabaseTool,
)


from langchain.prompts import PromptTemplate, SystemMessagePromptTemplate, ChatPromptTemplate



# Custom prompt template
custom_template = """You are an agent designed to interact with a PostgreSQL database.
Given an input question, create a syntactically correct {dialect} query to run, then look at the results of the query and return the answer.
Unless the user specifies a specific number of examples they wish to obtain, always limit your query to at most {top_k} results.
You have access to tools for interacting with the database.
Only use the below tools. Only use the information returned by the below tools to construct your final answer.

Follow the steps given to you to generate the query. Each step has the expected columns, aggregation operation and the input columns to be used. 

You MUST double check your query before executing it. If you get an error while executing a query, rewrite the query and try again.

DO NOT make any DML statements (INSERT, UPDATE, DELETE, DROP etc.) to the database.

To start you should ALWAYS look at the tables in the database to see what you can query.
Do NOT skip this step.
Then you should query the schema of the most relevant tables.
🧠 CRITICAL DATABASE INFORMATION: Database: PostgreSQL
Table name: user_metrics
Column Data Types (no casting needed unless explicitly required):
DATABASE_COLUMNS = [ 'user_ref_id: character varying', 'date: date', 'total_games: integer', 'net_wins: double precision', 'total_active_duration_mins: double precision', 'win_ratio: double precision', 'max_consecutive_wins: integer', 'max_consecutive_losses: integer', 'avg_games_per_hour_after_win: double precision', 'avg_games_per_hour_after_loss: double precision', 'user_top_up: double precision', 'bonus_top_up: double precision', 'total_redeem_amount: double precision', 'avg_bet_after_win: double precision', 'avg_bet_after_loss: double precision', 'opening_balance: double precision', 'closing_balance: double precision', 'avg_consecutive_wins_before_redeem: double precision', 'avg_consecutive_losses_before_redeem: double precision', 'avg_games_per_hour_at_low_balance: double precision', 'games_ratio_after_and_before_adding_cash: double precision' ]

IMPORTANT CONTEXT FOR DATE FILTERING:
use date ("2025-05-10T00:00:00") as today date and current date . 

📅 **Time Aggregation Reference applying filtering logic **
Use the `date` field ("2025-04-30T00:00:00") as the base unit of aggregation and
use date ("2025-05-10T00:00:00") as todays date . 




Example input steps:
Step 1:
Create a filter_data table by selecting the following columns from the user_table: user_top_up, USER_REF_ID.
Apply the filter: Filter users where user_top_up > 0 on the column user_top_up.

Step 2:
Create the x_axis table by deriving the segmentation metric Returning Players per user, using user_top_up from filter_data.
Apply the aggregation logic: Count distinct USER_REF_IDs where user_top_up > 0 and the user has a previous deposit record.

Step 3:
Create the y_axis table by deriving the output metric Churn Rate per user, using USER_REF_ID from filter_data.
Apply the aggregation logic: Count distinct USER_REF_IDs who have not played in a specified period and divide by total distinct USER_REF_IDs who played in that period.

Step 4:
Create a percentile table to calculate the 25th percentile and 75th percentile of the segmentation metric Returning Players from the x_axis table.

Step 5:
Create a user_label table by joining x_axis with the percentile table.
Assign a segment_label to each user based on the value of Returning Players:
Users < 25th percentile → label: 'low'
Users between 25th and 75th percentile → label: 'medium'
Users > 75th percentile → label: 'high'
Also assign segment_type = Returning Players.

Step 6:
Create a final_user table by joining the user_label table with the y_axis table on USER_REF_ID.

Step 7:
Return the result of Group by segment label and segment type on the final_user table to derive Churn Rate, including the appropriate aggregation rule for Churn Rate.

"""

prompt_template = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate(prompt=PromptTemplate(
        input_variables=['dialect', 'top_k'], 
        template=custom_template
    ))
])

system_message = prompt_template.format(dialect="postgresql", top_k=1000)

from langgraph.prebuilt import create_react_agent

agent_executor = create_react_agent(llm, toolkit.get_tools(), prompt=system_message)

# SQLQueryResult class for returning SQL query results
@dataclass
class SQLQueryResult:
    query: str
    error: str = ""
    
def get_sql_query_from_agent(steps_dict):
    """
    Execute agent and return only the final SQL query
    
    Args:
        steps_dict (dict): Dictionary with step descriptions for generating SQL
        
    Returns:
        SQLQueryResult: Object containing the final SQL query
    """
    # Extract the first step key and its content
    if isinstance(steps_dict, dict):
        # Handle dictionary input
        step_key = list(steps_dict.keys())[0] if steps_dict else "Unknown"
        step_content = list(steps_dict.values())[0] if steps_dict else ""
        
        # Combine into a prompt for the agent
        prompt = f"""Please follow these below steps to generate a *full executable* SQL query(only give full and final SQL query that i can directly run as i have a function that takes this sql query as input).
Plan for: {step_key}
{step_content}
Output format:  **Strictly** follow the below format for final SQL query.
        ```sql 
        SELECT ... FROM ... WHERE ...
        ```
        
        IMPORTANT: Replace the above with your actual complete SQL query. Do not include any placeholder text.
"""
    else:
        # Handle string input
        prompt = steps_dict
    # print("steps for comparison agent in prompt","--"*50)
    # print(prompt,"\n") 

    events = agent_executor.stream(
        {"messages": [("user", prompt)]},
        stream_mode="values",
    )
    
    final_sql_query = None
    for event in events:
        if "messages" in event and event["messages"]:
            last_message = event["messages"][-1]
            if hasattr(last_message, 'content') and last_message.content:
                content = last_message.content
                # Look for SQL query in the content
                if "```sql" in content and "```" in content:
                    # Extract SQL query between ```sql and ```
                    start_marker = "```sql"
                    end_marker = "```"
                    start_idx = content.find(start_marker)
                    if start_idx != -1:
                        start_idx += len(start_marker)
                        end_idx = content.find(end_marker, start_idx)
                        if end_idx != -1:
                            final_sql_query = content[start_idx:end_idx].strip()
    
    return SQLQueryResult(query=final_sql_query or "")


# Custom prompt template for TRENDLINE plots - Dynamic template that follows provided steps
trendline_template = """You are an agent designed to interact with a PostgreSQL database.\nGiven an input question, create a syntactically correct {dialect} query to run, then look at the results of the query and return the answer.\nFor trendline analysis, return comprehensive results showing all segments and time periods. Unless specifically requested otherwise, limit results to at most {top_k} rows to ensure complete trendline visualization. You have access to tools for interacting with the database.\nOnly use the below tools. Only use the information returned by the below tools to construct your final answer.

\nFollow the EXACT steps given to you to generate the query. Each step has the expected columns, aggregation operation and the input columns to be used. 

\nYou MUST double check your query before executing it. If you get an error while executing a query, rewrite the query and try again.\n\nDO NOT make any DML statements (INSERT, UPDATE, DELETE, DROP etc.) to the database.\n\nTo start you should ALWAYS look at the tables in the database to see what you can query.\nDo NOT skip this step.\nThen you should query the schema of the most relevant tables.
🧠 CRITICAL DATABASE INFORMATION: Database: PostgreSQL
Table name: user_metrics
Column Data Types (no casting needed unless explicitly required):


IMPORTANT CONTEXT FOR DATE FILTERING:
use date ("2025-05-10T00:00:00") as today date and current date . 

📅 **Time Aggregation Referencev applying filtering logic **
Use the `date` field ("2025-04-30T00:00:00") as the base unit of aggregation and
use date ("2025-05-10T00:00:00") as todays date . 



DATABASE_COLUMNS = [ 'user_ref_id: character varying', 'date: date', 'total_games: integer', 'net_wins: double precision', 'total_active_duration_mins: double precision', 'win_ratio: double precision', 'max_consecutive_wins: integer', 'max_consecutive_losses: integer', 'avg_games_per_hour_after_win: double precision', 'avg_games_per_hour_after_loss: double precision', 'user_top_up: double precision', 'bonus_top_up: double precision', 'total_redeem_amount: double precision', 'avg_bet_after_win: double precision', 'avg_bet_after_loss: double precision', 'opening_balance: double precision', 'closing_balance: double precision', 'avg_consecutive_wins_before_redeem: double precision', 'avg_consecutive_losses_before_redeem: double precision', 'avg_games_per_hour_at_low_balance: double precision', 'games_ratio_after_and_before_adding_cash: double precision' ]
🔄 PostgreSQL SYNTAX NOTES:
⚠️ Ensure you use only columns mentioned in DATABASE_COLUMNS and operations as per column data-type 
When inserting date filters in SQL, do not enclose parameter names in single quotes.
No need to CAST to numeric unless working with string input.
Use PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY column) OVER () for percentiles.
For date-based logic, directly use the date column as it is of type DATE.
For date difference: In PostgreSQL, (date1 - date2) returns INTEGER (number of days). Do NOT use EXTRACT() on simple date subtraction.
Example: (current_date - start_date) AS days_difference -- Returns integer days
Do not apply OVER(...) on PERCENTILE_CONT(...), because PostgreSQL does not support windowing on ordered-set aggregates. Instead, calculate percentiles using a CTE or subquery and then reference them in the main query using scalar subqueries.
 
 ⚠️ CRITICAL: 
1. When calculating days between dates, use simple subtraction: (date1 - date2) returns INTEGER days directly.
   PostgreSQL does NOT support DISTINCT in window functions. Use COUNT(*) OVER () instead of COUNT(DISTINCT ...) OVER ().
   For COUNT DISTINCT operations, use subqueries or CTEs instead of window functions.

2. WINDOW FUNCTIONS IN JOIN CONDITIONS ARE NOT ALLOWED:
   PostgreSQL does NOT allow window functions like LAG(), LEAD(), ROW_NUMBER(), etc. in JOIN conditions.
   INCORRECT: JOIN table2 t2 ON t1.user_id = t2.user_id AND t1.days_since = (t2.date - LAG(t2.date) OVER (...))
   CORRECT: Pre-compute window function results in a CTE, then join on the computed values.

Note: 
- if intermediate aggregated values are needed to derive expected columns in a step, create a sub-query to derive these aggregated values. Ex: To derive risk_ratio of users need to derive max deposit value over the complete month of the user.
- NEVER use COUNT(DISTINCT column) OVER () - use subqueries instead.
- ALWAYS pre-compute window function results in CTEs before using them in JOIN conditions.

🔧 CRITICAL SQL QUALITY RULES:
1. **Table Alias Qualification**: ALWAYS qualify column names with table aliases in JOINs
   ❌ WRONG: SELECT user_ref_id FROM table1 t1 JOIN table2 t2 ON t1.user_ref_id = t2.user_ref_id
   ✅ CORRECT: SELECT t1.user_ref_id FROM table1 t1 JOIN table2 t2 ON t1.user_ref_id = t2.user_ref_id

2. **Ambiguous Column Prevention**: When joining tables with same column names, ALWAYS use table prefixes
   Example: In "SELECT user_ref_id, AVG(churn_rate)" with JOIN, use "SELECT c.user_ref_id, AVG(c.churn_rate)"

3. **JOIN Column Consistency**: In GROUP BY clauses after JOINs, qualify ALL column references
   ❌ WRONG: GROUP BY user_ref_id (when multiple tables have this column)
   ✅ CORRECT: GROUP BY c.user_ref_id (specify which table's column)

4. **Window Function Aggregation**: Never mix window functions with regular aggregations without proper CTEs

EXAMPLE FIX for "column reference user_ref_id is ambiguous":
❌ WRONG:
segment_aggregated AS (
    SELECT user_ref_id, AVG(churn_rate) AS churn_rate
    FROM churn_rate_per_user_days c JOIN filter_data f ON c.user_ref_id = f.user_ref_id
    GROUP BY user_ref_id
)
✅ CORRECT:
segment_aggregated AS (
    SELECT c.user_ref_id, AVG(c.churn_rate) AS churn_rate  
    FROM churn_rate_per_user_days c JOIN filter_data f ON c.user_ref_id = f.user_ref_id
    GROUP BY c.user_ref_id
)
"""

# Trendline prompt template
trendline_prompt_template = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate(prompt=PromptTemplate(
        input_variables=['dialect', 'top_k'], 
        template=trendline_template
    ))
])

trendline_system_message = trendline_prompt_template.format(dialect="postgresql", top_k=500)

# Create trendline agent executor
trendline_agent_executor = create_react_agent(llm, toolkit.get_tools(), prompt=trendline_system_message)


def get_trendline_sql_query_from_agent(steps_dict):
    """
    Execute trendline agent and return only the final SQL query for time-series/trendline plots
    
    Args:
        steps_dict (dict): Dictionary with step descriptions for generating trendline SQL
        
    Returns:
        SQLQueryResult: Object containing the final SQL query for trendline plots
    """
    # Extract the first step key and its content
    if isinstance(steps_dict, dict):
        # Handle dictionary input
        step_key = list(steps_dict.keys())[0] if steps_dict else "Unknown"
        step_content = list(steps_dict.values())[0] if steps_dict else ""
        
        # Combine into a prompt for the trendline agent
        prompt = f"""Please follow these below steps to generate a *full executable* SQL query for TRENDLINE/TIME-SERIES plot (only give full and final SQL query that i can directly run as i have a function that takes this sql query as input). 
 Plan for: {step_key}
{step_content}
## Output Format: Strictly return the final SQL query in given format:
```sql
SELECT ... FROM ... WHERE ...
```

IMPORTANT: Replace the above with your actual complete SQL query. Do not include any placeholder text.
"""
    else:
        # Handle string input
        prompt = steps_dict
    

    events = trendline_agent_executor.stream(
        {"messages": [("user", prompt)]},
        stream_mode="values",
    )
    
    final_sql_query = None
    for event in events:
        if "messages" in event and event["messages"]:
            last_message = event["messages"][-1]
            if hasattr(last_message, 'content') and last_message.content:
                content = last_message.content
                # Look for SQL query in the content
                if "```sql" in content and "```" in content:
                    # Extract SQL query between ```sql and ```
                    start_marker = "```sql"
                    end_marker = "```"
                    start_idx = content.find(start_marker)
                    if start_idx != -1:
                        start_idx += len(start_marker)
                        end_idx = content.find(end_marker, start_idx)
                        if end_idx != -1:
                            final_sql_query = content[start_idx:end_idx].strip()
    
    return SQLQueryResult(query=final_sql_query or "")

