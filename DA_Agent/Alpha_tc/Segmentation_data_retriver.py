import pandas as pd
import sys
import os
from typing import Dict, Any, Optional

# Add parent directory to path to import Postgre_data_retriev
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Postgre_data_retriev import get_data

def get_segmentation_data_from_sql(sql_query: str) -> Dict[str, Any]:
    """
    Get segmentation data from database using direct SQL query.
    
    Args:
        sql_query: The SQL query string from segmentation_sql_generator
        
    Returns:
        Dict containing:
        - dataframe: pandas DataFrame with segmentation data
        - sql_query: The SQL query used
        - status: 'success' or 'error'
        - error_message: Error details if any
    """
    
    try:
        # Fetch data using the SQL query
        df = get_data(sql_query)
        
        return {
            "dataframe": df,
            "sql_query": sql_query,
            "status": "success",
            "error_message": None
        }
        
    except Exception as e:
        return {
            "dataframe": pd.DataFrame(),
            "sql_query": sql_query,
            "status": "error",
            "error_message": f"Error fetching segmentation data: {str(e)}"
        }
