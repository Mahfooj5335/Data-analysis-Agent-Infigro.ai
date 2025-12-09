import os
import base64
from dotenv import load_dotenv
import pandas as pd
from openai import OpenAI
from typing import Dict, Any, List, Tuple
import numpy as np
from alpha1 import run_alpha1_chain

def encode_image(image_path):
    """Encode image to base64 string."""
    try:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    except Exception as e:
        print(f"Error encoding image {image_path}: {e}")
        return None

def calculate_bar_chart_insights(
    alpha1_output: Dict[str, Any],
    data_path: str,
    plan_name: str
) -> str:
    """
    Analyzes bar chart data to identify problems and opportunities using delta analysis approach.
    
    Approach:
    1. Calculate average value of y-axis across all labels
    2. Calculate delta of each label from average
    3. Identify opportunities (+ve delta) and problems (-ve delta)
    4. Generate actionable insights based on analysis
    
    Args:
        alpha1_output: Complete output from alpha1 chain containing component of insight and bar chart plots
        plot_path: Path to the generated plot image
        plan_name: Name of the plan being analyzed
        
    Returns:
        str: Generated insight analysis with problems, opportunities, and recommendations
    """
    load_dotenv()
    openai_api_key = os.getenv("OPENAI_API_KEY")
    client = OpenAI(api_key=openai_api_key)

    
    

    
    
    
        
    csv_path=data_path
    print(f"Loading data from: {csv_path}")
        

            
            
        
    try:
            plot_data = pd.read_csv(csv_path)
            print(f"Successfully loaded CSV with shape: {plot_data.shape}")
            print(f"Columns: {plot_data.columns.tolist()}")
    except pd.errors.EmptyDataError:
            print(f"Error: CSV file is empty")
            
    except Exception as e:
            print(f"Error reading CSV: {str(e)}")
            
            

        

   
    component_of_insight = alpha1_output.get("Component of Insight", {})
    bar_chart_plots = alpha1_output.get("Bar_chart_plot", [])

    
    try:
        matching_plot = None
        print("\nAttempting to match plot data...")
        print(f"Number of bar chart plots in alpha1_output: {len(bar_chart_plots)}")
        
        for plot in bar_chart_plots:
            print("\nChecking plot:", plot.get("Description", "No description"))
            x_axis = plot.get("X-axis")
            y_axis = plot.get("Y-axis")
            print(f"Plot axes - X: {x_axis}, Y: {y_axis}")
            
            
            y_axis_metric = plot_data.columns[-1]
            print(f"DataFrame y-axis metric: {y_axis_metric}")
            
        
            if ('segment_label' in plot_data.columns and y_axis_metric in plot_data.columns):
                print("Found matching columns, using this plot configuration")
                matching_plot = plot
                break
            else:
                print("Required columns not found in DataFrame") 
                continue
                
    except Exception as e:
        print(f"Error in plot matching logic: {e}")
        return f"Error: Failed to match plot data for {plan_name}"

    if not matching_plot:
        print("\nNo matching plot found. Debug info:")
        print(f"Plot data shape: {plot_data.shape}")
        print(f"Plot data columns: {plot_data.columns}")
        print(f"First few rows:\n{plot_data.head()}")
        return f"Error: Could not find matching bar chart plot data for {plan_name}"

    
    combination_description = matching_plot.get("Description", "No description available")
    filter_condition = matching_plot.get("Filter", "No filter applied")
    filter_description = matching_plot.get("Filter_description", "No filter description")
    x_axis = matching_plot.get("X-axis", "Unknown X-axis")
    x_axis_description = matching_plot.get("X_axis_description", "No X-axis description")
    y_axis = matching_plot.get("Y-axis", "Unknown Y-axis")
    y_axis_description = matching_plot.get("Y_axis_description", "No Y-axis description")
    expected_insight = matching_plot.get("Insight", "No expected insight provided")

    
    if plot_data is None or plot_data.empty:
        return f"Error: No valid data available for combination ({plan_name})"
    
    if not data_path or not os.path.exists(data_path):
        return f"Error: Data file not found for combination ({plan_name}) at path: {data_path}"

    
    y_axis_metric = plot_data.columns[-1]  
    segment_labels = plot_data['segment_label']
    y_values = plot_data[y_axis_metric]
    user_counts = plot_data['user_count']  
    
    
    weighted_sum = sum(value * count for value, count in zip(y_values, user_counts))
    total_weight = sum(user_counts)
    overall_average = weighted_sum / total_weight if total_weight != 0 else 0
    
    deltas = []
    opportunities = []
    problems = []
    
    for label, value, count in zip(segment_labels, y_values, user_counts):
        delta = value - overall_average
        delta_percentage = (delta / overall_average) * 100 if overall_average != 0 else 0
        
        delta_info = {
            'label': label,
            'value': value,
            'delta': delta,
            'delta_percentage': delta_percentage,
            'user_count': count  
        }
        deltas.append(delta_info)
        
        if delta > 0:
            opportunities.append(delta_info)
        elif delta < 0:
            problems.append(delta_info)

    
    total_opportunity_users = sum([item['user_count'] for item in opportunities])
    total_problem_users = sum([item['user_count'] for item in problems])
    
   
    business_context = f"""
Business Scenario: {component_of_insight.get('Scenario', 'Not specified')}
Target User Segment: {component_of_insight.get('User Segment', 'Not specified')}
Expected Outcome: {component_of_insight.get('Outcome', 'Not specified')}
Action Sequence: {component_of_insight.get('Action Sequence', 'Not specified')}
Causation: {component_of_insight.get('Causation', 'Not specified')}
"""

  
    analysis_summary = f"""
DELTA ANALYSIS SUMMARY:
- Overall Average {y_axis}: {overall_average:.2f}
- Total Labels Analyzed: {len(plot_data)}
- Opportunities Identified: {len(opportunities)} ({total_opportunity_users} users)
- Problems Identified: {len(problems)} ({total_problem_users} users)

TOP OPPORTUNITIES (+ve delta):
{chr(10).join([f"• {item['label']}: {item['value']:.2f} (Δ +{item['delta']:.2f}, +{item['delta_percentage']:.1f}%)" for item in opportunities[:3]])}

TOP PROBLEMS (-ve delta):
{chr(10).join([f"• {item['label']}: {item['value']:.2f} (Δ {item['delta']:.2f}, {item['delta_percentage']:.1f}%)" for item in problems[:3]])}

COMBINATION DETAILS:
- X-axis (Labels): {x_axis}
- Y-axis (Metric): {y_axis}
- Filter Applied: {filter_condition}
- Plot: {plan_name}
"""

 
    plot_metadata = f"""
DATA METADATA:
- Combination Description: {combination_description}
- Filter: {filter_condition}
- Filter Description: {filter_description}
- X-axis: {x_axis}
- X-axis Description: {x_axis_description} 
- Y-axis: {y_axis}
- Y-axis Description: {y_axis_description}
- Expected Insight: {expected_insight}
"""

    message_content = [
        {
            "type": "text",
            "text": f"""You are a business analyst with experience of analysing plots of user actions.

Your role is to interpret the data analysis metrics of a bar chart, business context and definition of the plot given to you. Based on Derive problem, opportunity and actionable insights.

Given: 
 
ANALYSIS TYPE: BAR CHART DELTA ANALYSIS

BUSINESS CONTEXT:
{business_context}

DATA CONTEXT:
{plot_metadata}

DELTA ANALYSIS RESULTS:
{analysis_summary}


Instruction:

1. *Problem Identification*: 
   - What specific problems are revealed by the negative deltas and their business impact? 
   - Which user segments or categories are underperforming?
   - How do these problems relate to the expected insight and axis descriptions?
  

2. *Opportunity Identification*:
   - What opportunities are shown by positive deltas  and their business impact?
   - Which segments are outperforming and why?
   - How do these opportunities align with the expected insight?

3. *Actionable Recommendations for each user segment (create a segment_label)*:
 Incase negative deltas (problems), specific actions to address the identified problems: 
- derive user behaviour of based on the segment definition, plot description and business context
- derive recommendations centered to the user segment and behaviour
- how to improve the outcome metric mentioned in {business_context}
In case positive deltas (opportunities), strategies to capitalize on opportunities
- derive user behaviour of based on the segment definition, plot description and business context
- derive recommendations centered to the user segment and behaviour
- how to improve the outcome metric mentioned in {business_context}


Use this exact JSON structure for your response:

{{ “Problem”: [“insight1”, “insight3”, “insight3”],
	“Opportunities”: [“insight1”, “insight3”, “insight3”],
	“Actionable Recommendations”:[{{“segment_label1”:”insight_summary”}}]}}""" }
    ]

 


    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.1,  
            messages=[
                {
                    "role": "user",
                    "content": message_content
                }
            ]
        )
        
 
        final_insight = f"""
=== BAR CHART DELTA ANALYSIS ===

{analysis_summary}

=== BUSINESS INSIGHTS ===

{response.choices[0].message.content}

=== DELTA ANALYSIS APPENDIX ===

All Opportunities (sorted by impact):
{chr(10).join([f"{i+1}. {item['label']}: {item['value']:.2f} (Δ +{item['delta']:.2f}, +{item['delta_percentage']:.1f}%) - {item['user_count']} users" for i, item in enumerate(opportunities)])}

All Problems (sorted by impact):
{chr(10).join([f"{i+1}. {item['label']}: {item['value']:.2f} (Δ {item['delta']:.2f}, {item['delta_percentage']:.1f}%) - {item['user_count']} users" for i, item in enumerate(problems)])}
"""
        #print(final_insight)
        return final_insight
        
    except Exception as e:
        print(f"Error calling OpenAI API for combination : {e}")
        return f"Error generating insight for {plan_name}: {str(e)}"
    

# if __name__ == "__main__":
#     user_insight = (
#         "Users who withdraw and then engage with bonus offers tend to increase gameplay frequency shortly after cashing out, driven by time-sensitive offers."
#     )
        
#     alpha1_output = run_alpha1_chain(user_insight)
#     calculate_bar_chart_insights(
#         alpha1_output=alpha1_output,
#         data_path="Alpha_data/segment_data_20250913_211848.csv",
#         plan_name="Analysis Plan 1"
#     )