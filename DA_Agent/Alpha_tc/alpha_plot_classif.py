"""
Alpha Plot Classification Module

This module contains functions to classify plot characteristics from alpha chain1 output
based on behavior analysis type and x-axis classification type.
"""

import json
import os
from typing import Dict, List, Any
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from pydantic import BaseModel, Field

# Load environment variables
load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")

# Pydantic model for plot classification output
class PlotClassification(BaseModel):
    Behavior_analyzed: str = Field(..., description="Type of behavior analysis: state_based or overall")
    Type_of_x_axis_classification: str = Field(..., alias="Type_of_x-axis_classification", description="Type of x-axis classification: binary_value or value_boundaries")

    class Config:
        allow_population_by_field_name = True

# Plot classification prompt template
plot_classification_template = """You are an analytical agent. Your task is to classify the characteristics of a plot from its description.

Input: {plot_description}

Classification Dimensions:

Behavior_analyzed:
- state_based: Segmentation and outcome relation of user behavior on specific events or days (e.g., behavior at time of deposit, win, churn event).
- overall: Segmentation and outcomes are derived from metrics aggregated across a defined duration (e.g., average bet size over 30 days).

Type_of_x-axis_classification:
- binary_value: X-axis groups are yes/no or two discrete states.
- value_boundaries: X-axis groups are derived from ranges, bins, or thresholds of a continuous/distributional metric.

Output strictly in JSON format:
{{
  "Behavior_analyzed": "<state_based | overall>",
  "Type_of_x-axis_classification": "<binary_value | value_boundaries>"
}}

Customize_prompt:
example_transformation#state_based:(e.g., sum for each date and user -> segment-wise avg all dates for each user)

IMPORTANT: Respond only with the JSON object, no additional text or explanation.
"""

# Create the PromptTemplate
plot_classification_prompt = PromptTemplate(
    input_variables=["plot_description"],
    template=plot_classification_template
)

def classify_single_plot(plot_data: Dict[str, Any]) -> Dict[str, str]:
    """
    Classify a single plot from alpha chain1 output.
    
    Args:
        plot_data: Dictionary containing plot information with keys like Description, Filter, X-axis, Y-axis, Insight
        
    Returns:
        Dictionary with classification results
    """
    try:
        # Create LLM instance
        llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0, openai_api_key=openai_api_key)
        
        # Create chain
        chain = plot_classification_prompt | llm
        
        # Format plot data as input string
        plot_description = json.dumps(plot_data, indent=2)
        
        # Get classification from LLM
        response = chain.invoke({"plot_description": plot_description})
        raw_output = response.content.strip()
        
        # Clean and parse JSON response
        cleaned_output = raw_output
        if cleaned_output.startswith("```json"):
            cleaned_output = cleaned_output[7:]
        if cleaned_output.endswith("```"):
            cleaned_output = cleaned_output[:-3]
        cleaned_output = cleaned_output.strip()
        
        # Parse JSON
        classification_result = json.loads(cleaned_output)
        
        # Validate with Pydantic
        validated_result = PlotClassification.model_validate(classification_result)
        
        return {
            "Behavior_analyzed": validated_result.Behavior_analyzed,
            "Type_of_x-axis_classification": validated_result.Type_of_x_axis_classification
        }
        
    except Exception as e:
        print(f"❌ Error classifying plot: {str(e)}")
        return {
            "Behavior_analyzed": "unknown",
            "Type_of_x-axis_classification": "unknown",
            "error": str(e)
        }



def classify_single_combination_alpha1(plot_data: Dict[str, Any], plot_index: int) -> Dict[str, Any]:
    """
    Classify a single combination from alpha1 output for parallel processing.
    This function wraps classify_single_plot and adds metadata for parallel processing.
    
    Args:
        plot_data: Single plot data from alpha1 Bar_chart_plot
        plot_index: Index of the plot being processed (1-based)
        
    Returns:
        Dict containing:
        - combination_id: Identifier for the combination
        - plot_index: Index of the plot
        - classification: Classification results from classify_single_plot
        - status: success/error
        - error: Error message if any
    """
    try:
        combination_id = f"combination_{plot_index}"
        
        print(f"🔍 Classifying combination {plot_index} (ID: {combination_id})")
        
        # Use the existing classify_single_plot function
        classification_result = classify_single_plot(plot_data)
        
        # Check if classification was successful
        if "error" in classification_result:
            return {
                "combination_id": combination_id,
                "plot_index": plot_index,
                "classification": None,
                "status": "error",
                "error": classification_result["error"]
            }
        
        print(f"✅ Successfully classified combination {plot_index}")
        
        return {
            "combination_id": combination_id,
            "plot_index": plot_index,
            "classification": classification_result,
            "status": "success",
            "error": None
        }
        
    except Exception as e:
        error_msg = f"Error classifying combination {plot_index}: {str(e)}"
        print(f"❌ {error_msg}")
        
        return {
            "combination_id": f"combination_{plot_index}",
            "plot_index": plot_index,
            "classification": None,
            "status": "error",
            "error": error_msg
        }


# def process_combinations_parallel_classification(alpha1_output: Dict[str, Any]) -> Dict[str, Any]:
#     """
#     Process all combinations from alpha1 output for parallel classification.
#     This function is designed to work with parallel processing systems.
    
#     Args:
#         alpha1_output: Complete alpha1 output containing Bar_chart_plot list
        
#     Returns:
#         Dict containing classification results for all combinations
#     """
#     try:
#         # Extract bar chart plots
#         bar_chart_plots = alpha1_output.get("Bar_chart_plot", [])
        
#         if not bar_chart_plots:
#             return {
#                 "status": "error",
#                 "error": "No bar chart plots found in alpha1 output",
#                 "classifications": {}
#             }
        
#         print(f"🔄 Processing {len(bar_chart_plots)} combinations for parallel classification")
        
#         classifications = {}
        
#         for i, plot_data in enumerate(bar_chart_plots, 1):
#             combination_result = classify_single_combination_alpha1(plot_data, i)
#             combination_id = combination_result["combination_id"]
#             classifications[combination_id] = combination_result
        
#         # Count successful and failed classifications
#         successful = sum(1 for result in classifications.values() if result["status"] == "success")
#         failed = len(classifications) - successful
        
#         print(f"📊 Classification Summary: {successful} successful, {failed} failed")
        
#         return {
#             "status": "success",
#             "total_combinations": len(bar_chart_plots),
#             "successful_combinations": successful,
#             "failed_combinations": failed,
#             "classifications": classifications
#         }
        
#     except Exception as e:
#         return {
#             "status": "error",
#             "error": f"Error processing combinations for parallel classification: {str(e)}",
#             "classifications": {}
#         }
