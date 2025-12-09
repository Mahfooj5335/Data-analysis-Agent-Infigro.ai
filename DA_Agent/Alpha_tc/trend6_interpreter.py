import os
import base64
from dotenv import load_dotenv
import pandas as pd
from openai import OpenAI
from typing import Dict, Any, List, Tuple
import numpy as np
from scipy.interpolate import UnivariateSpline, interp1d
from scipy.ndimage import gaussian_filter1d
from trend1 import run_trendline_chain1

def encode_image(image_path):
    """Encode image to base64 string."""
    try:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    except Exception as e:
        print(f"Error encoding image {image_path}: {e}")
        return None

def calculate_instantaneous_slopes(x_values, y_values, method='gradient'):
    """
    Calculate instantaneous slopes at each point using standard gradient calculation.
    
    Args:
        x_values: Time points (x-axis)
        y_values: Metric values (y-axis)
        method: 'gradient' (standard numpy gradient - recommended), 'spline', or 'smoothed'
    
    Returns:
        slopes: Array of instantaneous slopes at each point
    """
    x_values = np.array(x_values)
    y_values = np.array(y_values)
    
    if method == 'gradient':

        slopes = np.gradient(y_values, x_values)
        
    elif method == 'spline':

        try:
            smoothing_factor = len(x_values) * 0.1  
            spline = UnivariateSpline(x_values, y_values, s=smoothing_factor)
            slopes = spline.derivative()(x_values)
        except Exception as e:
            print(f"Spline method failed, falling back to gradient: {e}")
            slopes = np.gradient(y_values, x_values)
        
    elif method == 'smoothed':
        
        try:
            smoothed_y = gaussian_filter1d(y_values, sigma=1.0)
            slopes = np.gradient(smoothed_y, x_values)
        except Exception as e:
            print(f"Smoothed method failed, falling back to gradient: {e}")
            slopes = np.gradient(y_values, x_values)
    
    else:
       
        print(f"Unknown method '{method}', using standard gradient")
        slopes = np.gradient(y_values, x_values)
    
    return slopes

def calculate_auc(x_values, y_values):
    """
    Calculate Area Under Curve (AUC) using trapezoidal rule.
    
    Args:
        x_values: Time points (x-axis)
        y_values: Metric values (y-axis)
    
    Returns:
        float: AUC value representing total engagement across the period
    """
    if len(x_values) < 2 or len(y_values) < 2:
        return 0.0
    
    
    auc = 0.0
    for i in range(len(x_values) - 1):
       
        avg_height = (y_values[i] + y_values[i + 1]) / 2
        width = x_values[i + 1] - x_values[i]
        auc += avg_height * width
    
    return auc

def categorize_slope_periods(slopes, x_values, y_values, threshold_percentile=75):
    """
    Categorize time periods based on slope characteristics.
    
    Args:
        slopes: Array of instantaneous slopes
        x_values: Time points
        y_values: Metric values for volatility calculation
        threshold_percentile: Percentile for defining significant slopes
    
    Returns:
        Dict with categorized periods and statistics
    """
    slopes_abs = np.abs(slopes)
    threshold = np.percentile(slopes_abs, threshold_percentile)

    
    acceleration_periods = []  
    deceleration_periods = [] 
    stagnation_periods = []    
    volatile_periods = []      
    
    
    window_size = min(5, len(y_values) // 2)  
    if window_size < 2:
        window_size = 2
    
    rolling_variances = []
    for i in range(len(y_values)):
        start_idx = max(0, i - window_size // 2)
        end_idx = min(len(y_values), i + window_size // 2 + 1)
        window_data = y_values[start_idx:end_idx]
        variance = np.var(window_data) if len(window_data) > 1 else 0
        rolling_variances.append(variance)
    
    rolling_variances = np.array(rolling_variances)
    variance_threshold = np.percentile(rolling_variances, 75)
    
    for i, (slope, x_val) in enumerate(zip(slopes, x_values)):
        period_info = {
            'time_point': x_val,
            'slope': slope,
            'slope_magnitude': abs(slope)
        }
        
        
        if rolling_variances[i] > variance_threshold:
            volatile_periods.append({**period_info, 'variation': rolling_variances[i]})
        
        
        if abs(slope) > threshold:
            if slope > 0:
                acceleration_periods.append(period_info)
            else:
                deceleration_periods.append(period_info)
        else:
            stagnation_periods.append(period_info)
    
    return {
        'acceleration': sorted(acceleration_periods, key=lambda x: x['slope'], reverse=True),
        'deceleration': sorted(deceleration_periods, key=lambda x: x['slope']),
        'stagnation': stagnation_periods,
        'volatile': sorted(volatile_periods, key=lambda x: x['variation'], reverse=True),
        'slope_stats': {
            'mean_slope': np.mean(slopes),
            'max_slope': np.max(slopes),
            'min_slope': np.min(slopes),
            'slope_std': np.std(slopes),
            'positive_slope_periods': len([s for s in slopes if s > 0]),
            'negative_slope_periods': len([s for s in slopes if s < 0]),
            'threshold_used': threshold,
            'auc': calculate_auc(x_values, y_values)
        }
    }

def calculate_trendline_insights(
    trend1_output: Dict[str, Any],
    data_path: str,
    plan_name: str,
    slope_method: str = 'gradient'
) -> str:
    """
    Analyzes trendline data to identify problems and opportunities using instantaneous slopes analysis.
    
    Approach:
    1. Calculate instantaneous slopes at each time point using standard gradient calculation
    2. Identify periods of acceleration, deceleration, stagnation, and volatility
    3. Analyze slope patterns to find problems and opportunities
    4. Generate actionable insights based on temporal slope analysis
    
    Args:
        trend1_output: Complete output from trend1 chain containing component of insight and trendline plots
        data_path: Path to the CSV data file
        plan_name: Name of the plan being analyzed
        slope_method: Method for calculating slopes ('gradient' - standard/recommended, 'spline', 'smoothed')
        
    Returns:
        str: Generated insight analysis with problems, opportunities, and recommendations
    """
    load_dotenv()
    openai_api_key = os.getenv("OPENAI_API_KEY")
    client = OpenAI(api_key=openai_api_key)

    csv_path = data_path
    print(f"Loading temporal data from: {csv_path}")
    
    try:
        plot_data = pd.read_csv(csv_path)
        print(f"Successfully loaded CSV with shape: {plot_data.shape}")
        print(f"Columns: {plot_data.columns.tolist()}")
    except pd.errors.EmptyDataError:
        print(f"Error: CSV file is empty")
        return f"Error: Empty data file for {plan_name}"
    except Exception as e:
        print(f"Error reading CSV: {str(e)}")
        return f"Error: Failed to read data for {plan_name}: {str(e)}"

    component_of_insight = trend1_output.get("Component of Insight", {})
    trendline_plots = trend1_output.get("trendline_plot", [])

    try:
        matching_plot = None
        print("\nAttempting to match trendline plot data...")
        print(f"Number of trendline plots in trend1_output: {len(trendline_plots)}")
        print(f"Available CSV columns: {plot_data.columns.tolist()}")
        
        for plot in trendline_plots:
            print("\nChecking plot:", plot.get("Description", "No description"))
            x_axis = plot.get("X-axis")
            y_axis = plot.get("Y-axis")
            print(f"Plot axes - X: {x_axis}, Y: {y_axis}")
            
            
            x_axis_found = x_axis and x_axis in plot_data.columns
            y_axis_found = y_axis and y_axis in plot_data.columns
            
            print(f"X-axis '{x_axis}' found in CSV: {x_axis_found}")
            print(f"Y-axis '{y_axis}' found in CSV: {y_axis_found}")
            
            
            if x_axis_found and y_axis_found:
                print(f"✓ Perfect match found! Using X: {x_axis}, Y: {y_axis}")
                matching_plot = plot
                break
            else:
                print(f"✗ No match - missing columns")
                print(f"  Missing: {[axis for axis, found in [(x_axis, x_axis_found), (y_axis, y_axis_found)] if not found]}")
                continue
                
    except Exception as e:
        print(f"Error in plot matching logic: {e}")
        return f"Error: Failed to match trendline plot data for {plan_name}"

    if not matching_plot:
        print("\nNo matching trendline plot found. Debug info:")
        print(f"Plot data shape: {plot_data.shape}")
        print(f"Plot data columns: {plot_data.columns}")
        print(f"First few rows:\n{plot_data.head()}")
        return f"Error: Could not find matching trendline plot data for {plan_name}"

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

    if matching_plot:
        time_col = matching_plot.get("X-axis")  
        metric_col = matching_plot.get("Y-axis")  
        
        segment_col = None
        segment_candidates = ['segment_label', 'segment', 'segment_type', 'category', 'group']
        for col in segment_candidates:
            if col in plot_data.columns:
                segment_col = col
                break
        
        print(f"✓ Using matched columns:")
        print(f"  Time (X-axis): {time_col}")
        print(f"  Metric (Y-axis): {metric_col}")
        print(f"  Segment column: {segment_col}")
        
        if not pd.api.types.is_numeric_dtype(plot_data[time_col]):
            print(f"Warning: Time column '{time_col}' is not numeric, will attempt conversion")
        if not pd.api.types.is_numeric_dtype(plot_data[metric_col]):
            print(f"Warning: Metric column '{metric_col}' is not numeric, will attempt conversion")
            
    else:
        print("\n✗ No matching trendline plot found!")
        print("Debug information:")
        print(f"Available plots: {len(trendline_plots)}")
        for i, plot in enumerate(trendline_plots):
            print(f"  Plot {i+1}: X='{plot.get('X-axis')}', Y='{plot.get('Y-axis')}'")
        print(f"CSV columns: {plot_data.columns.tolist()}")
        return f"Error: Could not find matching trendline plot data for {plan_name}. No plot axes match CSV columns."
    
    
    if segment_col and segment_col in plot_data.columns:
        
        segments = plot_data[segment_col].unique()
        print(f"Found {len(segments)} segments: {segments}")
        
        all_slopes_analysis = {}
        segment_summaries = []
        
        for segment in segments:
            segment_data = plot_data[plot_data[segment_col] == segment].copy()
            
            segment_data = segment_data.sort_values(time_col)
            
            try:
                x_values = pd.to_numeric(segment_data[time_col], errors='coerce').values
                y_values = pd.to_numeric(segment_data[metric_col], errors='coerce').values
            except Exception as e:
                print(f"Error converting data types for segment '{segment}': {e}")
                continue
            
            valid_indices = ~(np.isnan(x_values) | np.isnan(y_values))
            x_values = x_values[valid_indices]
            y_values = y_values[valid_indices]
            
            print(f"Analyzing segment '{segment}': {len(x_values)} data points")
            print(f"  Time range: {x_values.min():.2f} to {x_values.max():.2f}")
            print(f"  Metric range: {y_values.min():.2f} to {y_values.max():.2f}")
            
            
            try:
                slopes = calculate_instantaneous_slopes(x_values, y_values, method=slope_method)
                auc_value = calculate_auc(x_values, y_values)
                print(f"  Calculated {len(slopes)} slopes using {slope_method} method")
                print(f"  Slope range: {slopes.min():.4f} to {slopes.max():.4f}")
                print(f"  AUC (Area Under Curve): {auc_value:.4f}")
                slope_categories = categorize_slope_periods(slopes, x_values, y_values)
                
                all_slopes_analysis[segment] = {
                    'x_values': x_values,
                    'y_values': y_values,
                    'slopes': slopes,
                    'categories': slope_categories,
                    'data_points': len(x_values)
                }
                
                
                slope_stats = slope_categories['slope_stats']
                
                if slope_categories['acceleration']:
                    top_acc_slope = f"{slope_categories['acceleration'][0]['slope']:.4f}"
                    top_acc_time = slope_categories['acceleration'][0]['time_point']
                else:
                    top_acc_slope = "N/A"
                    top_acc_time = "None"

                if slope_categories['deceleration']:
                    top_dec_slope = f"{slope_categories['deceleration'][0]['slope']:.4f}"
                    top_dec_time = slope_categories['deceleration'][0]['time_point']
                else:
                    top_dec_slope = "N/A"
                    top_dec_time = "None"

                
                segment_summaries.append(f"""
                SEGMENT: {segment}
                - Data points: {len(x_values)}
                - Time range: {x_values[0]:.2f} to {x_values[-1]:.2f}
                - Metric range: {min(y_values):.2f} to {max(y_values):.2f}
                - AUC (Cumulative Engagement): {auc_value:.4f}
                - Slope range: {min(slopes):.4f} to {max(slopes):.4f}
                - Acceleration periods: {len(slope_categories['acceleration'])}
                - Deceleration periods: {len(slope_categories['deceleration'])}
                - Stagnation periods: {len(slope_categories['stagnation'])}
                - Top Acceleration: {top_acc_time} (Slope: {top_acc_slope})
                - Worst Deceleration: {top_dec_time} (Slope: {top_dec_slope})
                """)

                
            except Exception as e:
                print(f"Error analyzing segment '{segment}': {e}")
                continue
                
    else:
        
        print("No segment column found - analyzing as single trendline")
        
        
        plot_data_sorted = plot_data.sort_values(time_col)
       
        try:
            x_values = pd.to_numeric(plot_data_sorted[time_col], errors='coerce').values
            y_values = pd.to_numeric(plot_data_sorted[metric_col], errors='coerce').values
        except Exception as e:
            return f"Error: Could not convert data types - {e}"
        
        
        valid_indices = ~(np.isnan(x_values) | np.isnan(y_values))
        x_values = x_values[valid_indices]
        y_values = y_values[valid_indices]
        
        print(f"Single trendline analysis: {len(x_values)} data points")
        print(f"  Time range: {x_values.min():.2f} to {x_values.max():.2f}")
        print(f"  Metric range: {y_values.min():.2f} to {y_values.max():.2f}")
        
    
        slopes = calculate_instantaneous_slopes(x_values, y_values, method=slope_method)
        auc_value = calculate_auc(x_values, y_values)
        print(f"  Calculated {len(slopes)} slopes using {slope_method} method")
        print(f"  Slope range: {slopes.min():.4f} to {slopes.max():.4f}")
        print(f"  AUC (Area Under Curve): {auc_value:.4f}")
        slope_categories = categorize_slope_periods(slopes, x_values, y_values)
        
        all_slopes_analysis = {
            'overall': {
                'x_values': x_values,
                'y_values': y_values,
                'slopes': slopes,
                'categories': slope_categories,
                'data_points': len(x_values)
            }
        }
        segment_summaries = [f"Single trendline analysis performed on {time_col} vs {metric_col}"]
    
  
    if len(all_slopes_analysis) == 0:
        return f"Error: No valid segments found for analysis in {plan_name}"
    
    
    all_slopes = []
    all_accelerations = []
    all_decelerations = []
    all_volatile_periods = []
    all_auc_values = []
    
    for segment_name, analysis in all_slopes_analysis.items():
        all_slopes.extend(analysis['slopes'])
        all_accelerations.extend(analysis['categories']['acceleration'])
        all_decelerations.extend(analysis['categories']['deceleration'])
        all_volatile_periods.extend(analysis['categories']['volatile'])
        all_auc_values.append(analysis['categories']['slope_stats']['auc'])
    

    top_accelerations = sorted(all_accelerations, key=lambda x: x['slope'], reverse=True)[:5]
    top_decelerations = sorted(all_decelerations, key=lambda x: x['slope'])[:5]
    top_volatile_periods = sorted(all_volatile_periods, key=lambda x: x['variation'], reverse=True)[:3]
    

    overall_mean_slope = np.mean(all_slopes) if all_slopes else 0
    overall_std_slope = np.std(all_slopes) if all_slopes else 0
    total_data_points = sum([analysis['data_points'] for analysis in all_slopes_analysis.values()])
    total_auc = sum(all_auc_values) if all_auc_values else 0
    mean_auc = np.mean(all_auc_values) if all_auc_values else 0
    
    
    analysis_summary = f"""
MULTI-SEGMENT INSTANTANEOUS SLOPES & AUC ANALYSIS:
- Analysis Method: {slope_method}
- Total Segments Analyzed: {len(all_slopes_analysis)}
- Total Data Points: {total_data_points}
- Overall Mean Slope: {overall_mean_slope:.4f}
- Overall Slope Std Dev: {overall_std_slope:.4f}
- Total AUC (Cumulative Engagement): {total_auc:.4f}
- Mean AUC per Segment: {mean_auc:.4f}

SEGMENT-WISE BREAKDOWN:
{''.join(segment_summaries)}

CROSS-SEGMENT OPPORTUNITIES (Highest Positive Slopes):
{chr(10).join([f"• Time {item['time_point']}: Slope = +{item['slope']:.4f}" for item in top_accelerations]) if top_accelerations else "• No significant acceleration periods found"}

CROSS-SEGMENT PROBLEMS (Steepest Negative Slopes):
{chr(10).join([f"• Time {item['time_point']}: Slope = {item['slope']:.4f}" for item in top_decelerations]) if top_decelerations else "• No significant deceleration periods found"}

HIGH VOLATILITY PERIODS ACROSS SEGMENTS:
{chr(10).join([f"• Time {item['time_point']}: Slope = {item['slope']:.4f} (Volatility: {item['variation']:.4f})" for item in top_volatile_periods]) if top_volatile_periods else "• No high volatility periods detected"}

COMBINATION DETAILS:
- Time Axis: {time_col}
- Metric Axis: {metric_col}
- Segments: {list(all_slopes_analysis.keys())}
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
    
    business_context = f"""
Business Scenario: {component_of_insight.get('Scenario', 'Not specified')}
Target User Segment: {component_of_insight.get('User Segment', 'Not specified')}
Expected Outcome: {component_of_insight.get('Outcome', 'Not specified')}
Action Sequence: {component_of_insight.get('Action Sequence', 'Not specified')}
Causation: {component_of_insight.get('Causation', 'Not specified')}
"""

    message_content = [
        {
            "type": "text",
            "text": f""" You are an expert business analyst specializing in gaming analytics and temporal trend analysis using instantaneous slopes methodology and cumulative engagement (AUC) analysis.

ANALYSIS TYPE: TRENDLINE INSTANTANEOUS SLOPES & AUC ANALYSIS

Your task is to analyze the trendline using both instantaneous slopes analysis and Area Under Curve (AUC) metrics to identify temporal problems and opportunities, then provide actionable insights.

BUSINESS CONTEXT:
{business_context}

Plot CONTEXT:
{plot_metadata}

SLOPES & AUC ANALYSIS RESULTS:
{analysis_summary}

Instructions:

Derive overall overall behaviour: based on MULTI-SEGMENT analysis and data
Derive User gaming behaviour
Derive business context 

Provide segment wise inference:
Based on comprehensive instantaneous slopes and AUC analysis and the provided Plot CONTEXT and BUSINESS CONTEXT, infer user behaviour and engagement strategy

User gaming behaviour: Derive behaviour analysis segment analysis and plot_context. Sample dimensions of behaviour are volatility, intensity, hierarchy.
Compare segment specific parameter with MULTI-SEGMENT to derive comprehensive inference to infer user gaming behaviour
Derive current behaviour inference based on the latest trend from plot_data in comparison with overall segment behaviour

BUSINESS Impact: Analyze how this segment behaviour impacts outcome metric in the given business context. Sample dimensions of analysis: trustable, responsive, engaging, activity.
Compare segment specific behaviour with overall behaviour
Derive priority off this segment based on the how potent for growth and how effective they may respond to intervention. Based on  latest trend from plot_data in comparison with overall segment behaviour.

Intervention strategy: Based on business impact and user gaming behaviour suggest how this specific segment should handled to improve outcome metric for the given business context. 
Based on latest trend from plot_data in comparison with overall segment behaviour.


Focus data-driven insights that directly relate to both the slope patterns and AUC values. Provide clear, implementable recommendations.

Note : Return only this JSON. Do not include any explanation or wrap it inside another key.
{{ 
“Overall_insights”: {{“User gaming behaviour”: [“insight1”, “insight3”, “insight3”],
	“BUSINESS Impact”:[“insight1”, “insight3”, “insight3”]}},
“segment_insights”: [{{
“Segment”: “segment_label”,
“User gaming behaviour”: [“insight1”, “insight3”, “insight3”],
	“BUSINESS Impact”:[“insight1”, “insight3”, “insight3”],
	“Intervention strategy”: [“insight1”, “insight3”, “insight3”]
}}]
}}

Create segment_label based on segmentation metric in plot_context and label"""
        }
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
=== MULTI-SEGMENT TRENDLINE INSTANTANEOUS SLOPES & AUC ANALYSIS ===

{analysis_summary}

=== TEMPORAL BUSINESS INSIGHTS ===

{response.choices[0].message.content}

=== DETAILED SEGMENT ANALYSIS APPENDIX ===

SEGMENT-BY-SEGMENT BREAKDOWN:
{chr(10).join([f"""
--- SEGMENT: {segment_name} ---
Data Points: {analysis['data_points']}
AUC (Cumulative Engagement): {analysis['categories']['slope_stats']['auc']:.6f}
Acceleration Periods: {chr(10).join([f"  Time {item['time_point']}: Slope = +{item['slope']:.6f}" for item in analysis['categories']['acceleration']]) if analysis['categories']['acceleration'] else "  None"}
Problem Periods: {chr(10).join([f"  Time {item['time_point']}: Slope = {item['slope']:.6f}" for item in analysis['categories']['deceleration']]) if analysis['categories']['deceleration'] else "  None"}
Volatile Periods: {chr(10).join([f"  Time {item['time_point']}: Variation = {item['variation']:.6f}" for item in analysis['categories']['volatile']]) if analysis['categories']['volatile'] else "  None"}
""" for segment_name, analysis in all_slopes_analysis.items()])}

CROSS-SEGMENT SUMMARY:
- Total Segments: {len(all_slopes_analysis)}
- Total Data Points: {total_data_points}
- Overall Mean Slope: {overall_mean_slope:.6f}
- Overall Slope Std Dev: {overall_std_slope:.6f}
- Total AUC: {total_auc:.6f}
- Mean AUC per Segment: {mean_auc:.6f}
- Method Used: {slope_method}
"""
        
        #print(final_insight)
        return final_insight
        
    except Exception as e:
        print(f"Error calling OpenAI API for combination: {e}")
        return f"Error generating insight for {plan_name}: {str(e)}"


if __name__ == "__main__":
    user_insight = (
        "Users who withdraw and then engage with bonus offers tend to increase gameplay frequency shortly after cashing out, driven by time-sensitive offers."
    )
        
    trend1_output = run_trendline_chain1(user_insight)
    calculate_trendline_insights(
        trend1_output=trend1_output,
        data_path="Trend_data/segment_data_avg_session_length by avg_session_length over total_active_duration_mins_20251012_182139.csv",
        plan_name="Trendline Analysis Plan 1",
        slope_method='gradient'  
    )