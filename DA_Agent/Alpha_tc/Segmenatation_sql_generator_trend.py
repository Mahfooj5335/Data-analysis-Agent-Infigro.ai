

import os
import json
from typing import Dict, Any
from dotenv import load_dotenv

# Import the SQL toolkit components
from sqltool_query_gen import (
    get_sql_query_from_agent,
    SQLQueryResult,
    db,
    llm,
    toolkit
)


from langchain.prompts import PromptTemplate, SystemMessagePromptTemplate, ChatPromptTemplate
from langgraph.prebuilt import create_react_agent

# Load environment variables
load_dotenv()


TRENDLINE_SEGMENTATION_SQL_PROMPT = """You are an agent designed to interact with a PostgreSQL database for TRENDLINE SEGMENTATION DISTRIBUTION ANALYSIS.
Given segmentation steps for trendline analysis, create a syntactically correct {dialect} query to run, then look at the results of the query and return the answer.
Unless the user specifies a specific number of examples they wish to obtain, always limit your query to at most {top_k} results.
You have access to tools for interacting with the database.
Only use the below tools. Only use the information returned by the below tools to construct your final answer.

Follow the steps given to you to generate the query. Each step has the expected columns, aggregation operation and the input columns to be used for TRENDLINE SEGMENTATION HISTOGRAM/DISTRIBUTION ANALYSIS.

You MUST double check your query before executing it. If you get an error while executing a query, rewrite the query and try again.

DO NOT make any DML statements (INSERT, UPDATE, DELETE, DROP etc.) to the database.

To start you should ALWAYS look at the tables in the database to see what you can query.
Do NOT skip this step.
Then you should query the schema of the most relevant tables.

🧠 CRITICAL DATABASE INFORMATION FOR TRENDLINE SEGMENTATION: 
Database: PostgreSQL
Table name: user_metrics
Column Data Types (no casting needed unless explicitly required):
DATABASE_COLUMNS = [ 'user_ref_id: character varying', 'date: date', 'total_games: integer', 'net_wins: double precision', 'total_active_duration_mins: double precision', 'win_ratio: double precision', 'max_consecutive_wins: integer', 'max_consecutive_losses: integer', 'avg_games_per_hour_after_win: double precision', 'avg_games_per_hour_after_loss: double precision', 'user_top_up: double precision', 'bonus_top_up: double precision', 'total_redeem_amount: double precision', 'avg_bet_after_win: double precision', 'avg_bet_after_loss: double precision', 'opening_balance: double precision', 'closing_balance: double precision', 'avg_consecutive_wins_before_redeem: double precision', 'avg_consecutive_losses_before_redeem: double precision', 'avg_games_per_hour_at_low_balance: double precision', 'games_ratio_after_and_before_adding_cash: double precision' ]

IMPORTANT CONTEXT FOR DATE FILTERING:
use date ("2025-05-10T00:00:00") as today date and current date . 

📅 **Time Aggregation Reference applying filtering logic **
Use the `date` field ("2025-04-30T00:00:00") as the base unit of aggregation and
use date ("2025-05-10T00:00:00") as todays date . 

🔄 PostgreSQL SYNTAX NOTES:
⚠ Ensure you use only columns mentioned in DATABASE_COLUMNS and operations as per column data-type 
When inserting date filters in SQL, do not enclose parameter names in single quotes.
No need to CAST to numeric unless working with string input.
Use PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY column) for percentiles in CTEs/subqueries.
For date-based logic, directly use the date column as it is of type DATE.
For date difference: date1 - date2 returns an interval; use EXTRACT(DAY FROM ...) for days.
Do not apply OVER(...) on PERCENTILE_CONT(...), because PostgreSQL does not support windowing on ordered-set aggregates. Instead, calculate percentiles using a CTE or subquery and then reference them in the main query using scalar subqueries.

Note for Trendline Segmentation: 
* If intermediate aggregated values are needed to derive expected columns in a step for trendline segmentation, create a sub-query to derive these aggregated values.
* Follow the aggregation rules strictly for trendline analysis: per day per user → aggregate per user, unless explicitly stated otherwise.
* For trendline segmentation, ensure time-based analysis is properly structured with date grouping and user-level aggregation.

input trendline segmentation steps example :

Step-1  
Create a filter_data table by selecting the following columns from the user_table: user_top_up, user_ref_id, date. Apply the filter to include only those users who have recent activity for trendline analysis, specifically filtering users based on the date column. 

Step-2  
Create the x_axis table by deriving the segmentation metric number_of_deposits per user over time, using the user_top_up data from the filter_data table. Apply the aggregation logic to count the number of deposits per user over time. This logic applies to each user uniquely with time-based grouping for trendline visualization.

Step-3
Create a final_distribution_metrics table to calculate the mean, median, standard deviation, minimum, maximum, and percentiles (10th, 25th, 50th, 75th, 90th) of the segmentation metric number_of_deposits derived from the x_axis table. This will provide a comprehensive overview of the distribution of deposits per user for trendline segmentation buckets.
"""


trendline_segmentation_prompt_template = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate(prompt=PromptTemplate(
        input_variables=['dialect', 'top_k'], 
        template=TRENDLINE_SEGMENTATION_SQL_PROMPT
    ))
])

# Create trendline segmentation-specific agent
def create_trendline_segmentation_agent():
    """Create SQL agent specifically for trendline segmentation analysis"""
    # Format the prompt template with required variables
    system_message = trendline_segmentation_prompt_template.format(dialect="postgresql", top_k=100)
    return create_react_agent(llm, toolkit.get_tools(), prompt=system_message)

def generate_trendline_segmentation_sql(segmentation_steps: str) -> Dict[str, Any]:
    """
    Generate SQL query specifically for trendline segmentation analysis from segmentation steps.

    This function creates a dedicated trendline segmentation SQL agent that understands
    trendline segmentation-specific requirements and generates appropriate distribution queries.

    Args:
        segmentation_steps: The segmentation steps text from Segmentation_steps_trend script

    Returns:
        Dict containing:
        - sql_query: Generated SQL query string
        - segmentation_steps: Input segmentation steps
        - is_valid: Boolean indicating if SQL is valid
        - status: 'success' or 'error'
        - error_message: Error details if any
    """

    try:
        #  Create trendline segmentation-specific SQL agent
        trendline_segmentation_agent = create_trendline_segmentation_agent()

        #  Generate SQL query using the trendline segmentation agent
        print(f"🔄 Generating SQL for trendline segmentation steps...")

        # Format the prompt for trendline segmentation analysis
        prompt = f"""Please follow these trendline segmentation steps to generate a full executable SQL query for TRENDLINE SEGMENTATION DISTRIBUTION ANALYSIS:

{segmentation_steps}

CRITICAL REQUIREMENTS:
1. Generate a COMPLETE, EXECUTABLE SQL query (not placeholder text)
2. Use actual PostgreSQL syntax with real column names from user_metrics table
3. DO NOT use placeholder text like "..." or "SELECT ... FROM ... WHERE ..."
4. Return ONLY the SQL query - no markdown formatting, no code blocks, no explanations

IMPORTANT: Your response should be ONLY the SQL query that can be directly executed in PostgreSQL.

The query should follow this structure for trendline segmentation:
- WITH filter_data AS (...) for filtering (with date column for trendline analysis)
- WITH x_axis AS (...) for segmentation metric calculation per user over time
- WITH final_distribution_metrics AS (...) for statistical calculations
- Final SELECT statement

Return the complete SQL query without any formatting or explanations."""

        events = trendline_segmentation_agent.stream(
            {"messages": [("user", prompt)]},
            stream_mode="values",
        )

        final_sql_query = None
        for event in events:
            if "messages" in event and event["messages"]:
                last_message = event["messages"][-1]
                if hasattr(last_message, 'content') and last_message.content:
                    content = last_message.content
                    print(f"🔍 Agent response content: {content[:200]}...")
                    
                    # Since we're asking for plain SQL (no code blocks), use the entire content
                    # But first try to extract from code blocks if present (backward compatibility)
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
                                print(f"✅ Extracted SQL from code block: {final_sql_query[:100]}...")
                    else:
                        # Use the entire content as SQL query (new behavior)
                        final_sql_query = content.strip()
                        print(f"✅ Using entire response as SQL: {final_sql_query[:100]}...")

        print(f"🔍 Final SQL query result: {'Found' if final_sql_query else 'Not found'}")

        if not final_sql_query or not final_sql_query.strip():
            return {
                "sql_query": "",
                "segmentation_steps": segmentation_steps,
                "is_valid": False,
                "status": "error",
                "error_message": "Trendline segmentation SQL agent failed to generate query"
            }

        # Check for placeholder SQL (common LLM issue)
        if "..." in final_sql_query or "SELECT ... FROM" in final_sql_query:
            return {
                "sql_query": final_sql_query,
                "segmentation_steps": segmentation_steps,
                "is_valid": False,
                "status": "error",
                "error_message": "LLM generated placeholder SQL instead of actual query. The agent returned instructional text rather than executable SQL."
            }

        # Step 3: Validate the generated SQL
        validation_result = validate_trendline_sql_query(final_sql_query)

        return {
            "sql_query": final_sql_query,
            "segmentation_steps": segmentation_steps,
            "is_valid": validation_result["is_valid"],
            "status": "success" if validation_result["is_valid"] else "error",
            "error_message": validation_result.get("error_message")
        }

    except Exception as e:
        return {
            "sql_query": "",
            "segmentation_steps": segmentation_steps,
            "is_valid": False,
            "status": "error",
            "error_message": f"Error generating trendline segmentation SQL: {str(e)}"
        }

def validate_trendline_sql_query(sql_query: str) -> Dict[str, Any]:
    """
    Validate the generated SQL query by testing it on the database.
    
    Args:
        sql_query: The SQL query to validate
        
    Returns:
        Dict with validation results
    """
    
    try:
        # Test the query execution with EXPLAIN
        test_query = f"EXPLAIN {sql_query}"
        result = db.run(test_query)
        
        return {
            "is_valid": True,
            "execution_plan": result,
            "error_message": None
        }
        
    except Exception as e:
        return {
            "is_valid": False,
            "execution_plan": None,
            "error_message": f"SQL validation failed: {str(e)}"
        }

# Legacy function for backward compatibility
def generate_trendline_segmentation_sql_legacy(
    segmentation_column: str,
    segmentation_logic: str,
    segmentation_metric: str,
    feature_name: str,
    filter_logic: str
) -> str:
    """
    Legacy function for backward compatibility.
    Generate SQL query for trendline segmentation based on provided parameters.
    
    Args:
        segmentation_column: Column used for segmentation
        segmentation_logic: Logic for segmentation
        segmentation_metric: Derived metric name
        feature_name: Filter column name
        filter_logic: Filter logic applied
        
    Returns:
        String containing the generated SQL query for trendline analysis
    """
    
    # Import and use the segmentation steps generation function
    from Alpha_tc.Segmentation_steps_trend import select_and_execute_segmentation_prompt_trend
    
    # Generate segmentation steps using the proper function
    segmentation_steps_result = select_and_execute_segmentation_prompt_trend(
        segmentation_column=segmentation_column,
        segmentation_logic=segmentation_logic,
        segmentation_metric=segmentation_metric,
        feature_name=feature_name,
        filter_logic=filter_logic
    )
    
    # Extract the steps content - no fallback, must use proper steps
    if isinstance(segmentation_steps_result, dict) and "steps_content" in segmentation_steps_result:
        trendline_steps = segmentation_steps_result["steps_content"]
        print(f"✅ Using segmentation steps from Segmentation_steps_trend.py")
    else:
        error_msg = f"❌ Error in segmentation steps generation: {segmentation_steps_result}"
        print(error_msg)
        return SQLQueryResult(query="", error=error_msg)
    
    # Use the new function that returns a dict and extract the sql_query
    result = generate_trendline_segmentation_sql(trendline_steps)
    return result.get("sql_query", "")
