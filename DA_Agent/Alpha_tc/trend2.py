# Import needed components from langchain
try:
    from langchain_openai import ChatOpenAI
    from langchain_core.prompts import PromptTemplate
    USE_NEW_IMPORTS = True
except ImportError:
    from langchain_community.chat_models import ChatOpenAI
    from langchain.prompts import PromptTemplate
    USE_NEW_IMPORTS = False

from typing import Dict, List, Optional, Any
import json
import os
from dotenv import load_dotenv

# 🔐 Load OpenAI Key
load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")



trend2_prompt = PromptTemplate(
    input_variables=["bar_chart_plot"],
    template="""You are a senior business and data analyst working in a gaming company. Your task is to map metrics required for trendline plotting to appropriate features in our daily user actions database.

Objective:
Map each input metric to a relevant feature in the dataset and define the transformation logic to compute it from that feature. Ensure accurate behavioral mapping — do not guess or extrapolate.

Instructions:
1.Review the metric and descriptions.
2. For each metric filter, x-axis, y-axis, segmentation:
  - Identify the corresponding feature(s) from the dataset below.
- Describe the metric granularity (per day, per user, avg) and relation between mapped feature and input metric
   - Explain transformation logic needed to derive the metric (e.g., sum for each date and user -> avg all dates for each user ).
3. Explain transformation logic needed to derive the metric as sequence of steps
4. Incase of multiple filter metrics create multiple filter metric in output




!! Skip metrics you cannot confidently map. Do not guess or make proxy mappings.
!! Don't use any new feature in description and transformation logic
!! Assume aggregation is done per user, per day using `"date"` as the anchor.


🧠 **Assumptions**
- Consider a one day a one session incase of any session level metrics
- No synthetic derivation or AI guessing is allowed — mappings must be exact.


---
📅 **Time Aggregation Reference**
Use the `date` field (`"2025-04-30T00:00:00"`) as the base unit of aggregation when applying filtering logic across time windows.

---
Available Features:
          "USER_REF_ID": "199826",
          "date": "2025-04-30T00:00:00",
          "total_games": 1,
          "net_wins": 0.0,
          "total_active_duration_mins": 0.0,
          "win_ratio": 0.0,
          "max_consecutive_wins": 0,
          "max_consecutive_losses": 1,
          "avg_games_per_hour_after_win": 0,
          "avg_games_per_hour_after_loss": 0,
          "user_top_up": 0.0,
          "bonus_top_up": 0.0,
          "total_redeem_amount": 0.0,
          "avg_bet_after_win": 0,
          "avg_bet_after_loss": 0,
          "opening_balance": 0.0,
          "closing_balance": 0.0,
          "avg_consecutive_wins_before_redeem": 0.0,
          "avg_consecutive_losses_before_redeem": 0.0,
          "avg_games_per_hour_at_low_balance": 0.0,
          "games_ratio_after_and_before_adding_cash": 0

 Business Assumptions:
1. `total_bet_amount` = revenue.
2. Time filtering uses "date" as the window anchor.
3. No synthetic mappings allowed. Accuracy is critical.



---
✅ Output JSON Format:


🚨 IMPORTANT: Replace "Metric Name" below with actual metric names from the input data!


---

Output Format (JSON Only):
{{
  "X-axis (time)": {{
    "x_metric": "metric_name",
    "Mapped Feature": "feature_name",
    "Aggregation / Filtering / Extraction logic": "e.g., daily count"
  }},
  "Y-axis": {{
    "y_metric": "metric_name",
    "Mapped Feature": "feature_name",
    "Aggregation / Filtering / Extraction logic": "e.g., daily average"
  }},
  "Segmentation/Legend": {{
    "segmentation_metric": "metric_name",
    "Mapped Feature": "feature_name",
    "Aggregation / Filtering / Extraction logic": "e.g., by user level"
  }},
  "filter1": {{
  "filter_metric": "metric_name",
    "Mapped Feature": "feature_name",
    "Aggregation / Filtering / Extraction Logic": "e.g., avg value for each user -> classify users"
  }},
   "filter2": {{
     "filter_metric": "metric_name",
    "Mapped Feature": "feature_name",
    "Aggregation / Filtering / Extraction Logic": "e.g., avg value for each user -> classify users"
  }}
}}




Notes:
- **x_metric**: Represents time, typically daily.
- **y_metric**: Represents the action or outcome metric.
-**segmentation_metric**: Used for legends, slices, or cohorting.
- **Mapped Feature**: Name of the field from our DB feature set.
- **Logic**: Exact transformation/extraction/aggregation to derive the metric.
- **Segmentation**: Used for legends, slices, or cohorting — e.g., "avg_bet_after_win" binned into quantiles.
- filter: The metric to filter the data


Response Requirements:
Return **only** the JSON. Do **not** include any other text, keys, or explanations.



Input Data:
{bar_chart_plot}
"""
)


def get_trend2_chain():
    # Initialize LLM
    llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0, openai_api_key=openai_api_key)
    
    if USE_NEW_IMPORTS:
        # Create chain using newer API
        chain = trend2_prompt | llm
    else:
        # Use traditional chain
        from langchain.chains import LLMChain
        chain = LLMChain(llm=llm, prompt=trend2_prompt)
    
    return chain



def run_trend2_chain_single_plot(plot_data: Dict, plot_index: int) -> Dict:
    """Run the trend2 chain on a single plot from trend1 output."""
    try:
        # Get chain
        chain = get_trend2_chain()
        
        # Format the input data as a JSON string
        input_data_str = json.dumps(plot_data, indent=2)
        
        if USE_NEW_IMPORTS:
            response = chain.invoke({"bar_chart_plot": input_data_str})
            raw_output = response.content if hasattr(response, 'content') else str(response)
        else:
            raw_output = chain.run(bar_chart_plot=input_data_str)
        
        # Parse the output
        try:
            # Clean the raw output first to remove markdown code block markers
            cleaned_output = raw_output
            if "```json" in cleaned_output:
                start_marker = "```json"
                end_marker = "```"
                start_idx = cleaned_output.find(start_marker)
                if start_idx != -1:
                    start_idx += len(start_marker)
                    end_idx = cleaned_output.find(end_marker, start_idx)
                    if end_idx != -1:
                        cleaned_output = cleaned_output[start_idx:end_idx].strip()
            elif "```" in cleaned_output:
                start_marker = "```"
                end_marker = "```"
                start_idx = cleaned_output.find(start_marker)
                if start_idx != -1:
                    start_idx += len(start_marker)
                    end_idx = cleaned_output.find(end_marker, start_idx)
                    if end_idx != -1:
                        cleaned_output = cleaned_output[start_idx:end_idx].strip()
            
            # Parse JSON directly without Pydantic validation
            parsed_output = json.loads(cleaned_output)
            
            # Add plot prefix to distinguish between plots
            result = {}
            for metric_name, mapping in parsed_output.items():
                # Keep the original metric names but add plot prefix for uniqueness
                plot_key = f"Plot_{plot_index}_{metric_name}"
                result[plot_key] = mapping
                
            return result
                
        except Exception as parse_error:
            print(f"❌ Error parsing output for plot {plot_index}: {parse_error}")
            return {
                "error": f"Parse error for plot {plot_index}: {str(parse_error)}",
                "error_type": "ParseError"
            }
            
    except Exception as e:
        print(f"❌ Error processing plot {plot_index}: {e}")
        return {
            "error": str(e),
            "error_type": type(e).__name__
        }
