"""
Trend Plot Classification Module

This module contains functions to classify plot characteristics from trend chain1 output
based on temporal analysis type and trend pattern classification.
Adapted for trendline plots which have different characteristics than comparison plots.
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

class TrendPlotClassification(BaseModel):
    Behavior_analyzed: str = Field(..., description="Type of behavior analysis: state_based or overall")
    Type_of_segmentation: str = Field(..., description="Type of segmentation: binary_value, categorical, or value_boundaries")

    class Config:
        allow_population_by_field_name = True

trend_plot_classification_template = """You are an analytical agent. Your task is to classify the characteristics of a trendline plot from its description.

Input: {{
"Description": "...",
"Filter": "...",
"Filter_description": "...",
"Segmentation_metric": "...",
"Segmentation_metric_description": "...",
"X-axis": "...",
"X_axis_description": "...",
"Y-axis": "...",
"Y_axis_description": "...",
"Insight": "..."
}}

Classification Dimensions:
Behavior_analyzed

state_based: Segmentation and outcome relation of user behavior on specific events or days (e.g., behavior after withdrawal, deposit, win, churn event).

overall: Segmentation and outcomes are derived from metrics aggregated across a defined duration (e.g., average trend of bet size over 30 days).

Type_of_segmentation

binary_value: Segmentation groups are yes/no or two discrete states.

categorical: Segmentation groups are more than two discrete categories (e.g., cautious, moderate, aggressive).

value_boundaries: Segmentation groups are derived from ranges, bins, or thresholds of a continuous/distributional metric.

Output strictly in JSON format:
{{
  "Behavior_analyzed": "<state_based | overall>",
  "Type_of_segmentation": "<binary_value | categorical | value_boundaries>"
}}

Customize_prompt:
example_transformation#state_based:(e.g., daily values since event -> group-wise trend across days)


"""

# Create the PromptTemplate
trend_plot_classification_prompt = PromptTemplate(
    input_variables=["plot_description"],
    template=trend_plot_classification_template
)

def classify_single_trend_plot(plot_data: Dict[str, Any]) -> Dict[str, str]:
    """
    Classify a single trend plot from trend chain1 output.
    
    Args:
        plot_data: Dictionary containing trend plot information with keys like Description, X-axis, Y-axis, Insight
        
    Returns:
        Dictionary with classification results
    """
    try:
        # Create LLM instance
        llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0, openai_api_key=openai_api_key)
        
        # Create chain
        chain = trend_plot_classification_prompt | llm
        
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
        validated_result = TrendPlotClassification.model_validate(classification_result)
        
        return {
            "Behavior_analyzed": validated_result.Behavior_analyzed,
            "Type_of_segmentation": validated_result.Type_of_segmentation
        }
        
    except Exception as e:
        print(f"❌ Error classifying trend plot: {str(e)}")
        return {
            "Behavior_analyzed": "unknown",
            "Type_of_segmentation": "unknown",
            "error": str(e)
        }

def classify_trend_chain1_output(trend1_output: Dict[str, Any]) -> Dict[str, Any]:
    """
    Classify all trend plots from trend chain1 output.
    
    Args:
        trend1_output: Complete trend1 chain output containing Trend_line_plot list
        
    Returns:
        Dictionary with classification results for all trend plots
    """
    print("🔍 Starting trend plot classification for trend chain1 output...")
    
    # Extract trend line plots
    trend_line_plots = trend1_output.get("Trend_line_plot", [])
    
    if not trend_line_plots:
        print("❌ No trend line plots found in trend1 output")
        return {
            "status": "error",
            "error": "No trend line plots found in trend1 output",
            "classifications": []
        }
    
    classifications = []
    total_plots = len(trend_line_plots)
    
    print(f"📊 Found {total_plots} trend plots to classify")
    
    for i, plot_data in enumerate(trend_line_plots, 1):
        print(f"🔄 Classifying trend plot {i}/{total_plots}...")
        
        # Classify this plot
        classification = classify_single_trend_plot(plot_data)
        
        # Add plot metadata
        plot_classification = {
            "plot_index": i,
            "plot_description": plot_data.get("Description", "No description"),
            "classification": classification
        }
        
        classifications.append(plot_classification)
        
        if "error" not in classification:
            print(f"✅ Trend plot {i} classified: {classification['Behavior_analyzed']}, {classification['Type_of_segmentation']}")
        else:
            print(f"❌ Trend plot {i} classification failed: {classification['error']}")
    
    # Calculate summary statistics
    successful_classifications = [c for c in classifications if "error" not in c["classification"]]
    failed_classifications = len(classifications) - len(successful_classifications)
    
    # Count classification types
    behavior_counts = {}
    segmentation_counts = {}
    
    for classification in successful_classifications:
        behavior = classification["classification"]["Behavior_analyzed"]
        segmentation = classification["classification"]["Type_of_segmentation"]
        
        behavior_counts[behavior] = behavior_counts.get(behavior, 0) + 1
        segmentation_counts[segmentation] = segmentation_counts.get(segmentation, 0) + 1
    
    result = {
        "status": "success",
        "total_plots": total_plots,
        "successful_classifications": len(successful_classifications),
        "failed_classifications": failed_classifications,
        "classifications": classifications,
        "summary": {
            "behavior_analysis_distribution": behavior_counts,
            "segmentation_type_distribution": segmentation_counts
        }
    }
    
    print(f"📋 Trend Classification Summary:")
    print(f"   ✅ Successful: {len(successful_classifications)}/{total_plots}")
    print(f"   ❌ Failed: {failed_classifications}/{total_plots}")
    print(f"   📊 Behavior Analysis: {behavior_counts}")
    print(f"   📊 Segmentation Types: {segmentation_counts}")
    
    return result

def save_trend_classification_results(classification_results: Dict[str, Any], output_file: str = None) -> str:
    """
    Save trend classification results to a JSON file.
    
    Args:
        classification_results: Results from classify_trend_chain1_output
        output_file: Optional output filename. If None, generates timestamp-based name
        
    Returns:
        Path to the saved file
    """
    if output_file is None:
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = f"trend_plot_classifications_{timestamp}.json"
    
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(classification_results, f, indent=2, ensure_ascii=False)
        
        print(f"💾 Trend classification results saved to: {output_file}")
        return output_file
        
    except Exception as e:
        print(f"❌ Error saving trend classification results: {str(e)}")
        return ""

