import pandas as pd
import numpy as np
import json
import os
from typing import List, Dict
import matplotlib.pyplot as plt
import seaborn as sns
import re
from groq import Groq
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, BatchSpanProcessor
from opentelemetry.sdk.resources import Resource

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
CSV_FILE_PATH = "RA_Application_Task.csv"
MODEL_NAME = "llama-3.3-70b-versatile"
OUTPUT_DIR = "results"

def setup_observability():
    resource = Resource.create({
        "service.name": "llm-home-valuation",
        "service.version": "1.0.0"
    })
    provider = TracerProvider(resource=resource)
    console_exporter = ConsoleSpanExporter()
    provider.add_span_processor(BatchSpanProcessor(console_exporter))
    trace.set_tracer_provider(provider)
    return trace.get_tracer(__name__)

tracer = setup_observability()

def load_data(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
    
    column_mapping = {}
    for col in df.columns:
        if 'bathroom' in col:
            column_mapping[col] = 'bathrooms'
        elif 'year' in col and 'built' in col:
            column_mapping[col] = 'yearbuilt'
        elif 'lot' in col and 'size' in col:
            column_mapping[col] = 'lot_size'
        elif 'price' in col or 'sale' in col:
            column_mapping[col] = 'sale_price'
    
    if column_mapping:
        df.rename(columns=column_mapping, inplace=True)
    
    return df

def create_prompt_variants(beds: int, baths: float, lot_size: int, year_built: int) -> List[str]:
    age = 2024 - year_built
    return [
        f"Estimate the market value of a home with {beds} bedrooms, {baths} bathrooms, "
        f"lot size of {lot_size} sq ft, built in {year_built}. Provide only a numeric dollar amount.",
        
        f"As a real estate appraiser, estimate the value of this property: {beds} bed, "
        f"{baths} bath, {lot_size} sq ft lot, {age} years old (built {year_built}). "
        f"What is the estimated market value in dollars? Provide only the dollar amount.",
        
        f"Based on comparable sales in the area, estimate the fair market value for: "
        f"{beds} bedrooms, {baths} bathrooms, {lot_size} square foot lot, constructed in {year_built}. "
        f"Give me just the dollar value.",
        
        f"Property features: Bedrooms={beds}, Bathrooms={baths}, LotSize={lot_size} sqft, "
        f"Age={age} years. Estimated value in USD? Just the number please.",
        
        f"What is the estimated value of a {year_built} home with {beds} beds, {baths} baths, "
        f"and a {lot_size} sqft lot? Give me the dollar amount only."
    ]

def extract_value_from_response(response_text: str) -> float:
    text = response_text.lower().replace('$', '').replace(',', '')
    patterns = [
        r'(\d{3,7})(?:\.\d{2})?',
        r'(?:is|value|worth|estimate|price).*?(\d{3,7})',
        r'(\d{3,7}).*?(?:dollars|usd)',
    ]
    
    for pattern in patterns:
        matches = re.findall(pattern, text)
        if matches:
            try:
                value = float(matches[0])
                if 50000 <= value <= 1000000:
                    return value
            except:
                continue
    return None

def call_llama_api(prompt: str, span_name: str, client: Groq) -> Dict:
    with tracer.start_as_current_span(span_name) as span:
        span.set_attribute("prompt.length", len(prompt))
        span.set_attribute("model", MODEL_NAME)
        
        try:
            response = client.chat.completions.create(
                messages=[
                    {"role": "system", "content": "You are a real estate appraiser. Provide only numerical estimates."},
                    {"role": "user", "content": prompt}
                ],
                model=MODEL_NAME,
                temperature=0.7,
                max_tokens=100
            )
            
            response_text = response.choices[0].message.content
            estimated_value = extract_value_from_response(response_text)
            
            span.set_attribute("response.length", len(response_text))
            span.set_attribute("tokens.prompt", response.usage.prompt_tokens)
            span.set_attribute("tokens.completion", response.usage.completion_tokens)
            span.set_attribute("tokens.total", response.usage.total_tokens)
            span.set_attribute("estimated_value", estimated_value if estimated_value else 0)
            
            return {
                "estimated_value": estimated_value,
                "prompt": prompt,
                "response": response_text,
                "tokens": {
                    "prompt": response.usage.prompt_tokens,
                    "completion": response.usage.completion_tokens,
                    "total": response.usage.total_tokens
                }
            }
        except Exception as e:
            span.set_attribute("error", str(e))
            return None

def estimate_home_value(row: pd.Series, client: Groq, num_variants: int = 5) -> Dict:
    with tracer.start_as_current_span("estimate_home_value") as span:
        zpid = row.get('zpid', row.get('comparable_zpid', 'unknown'))
        span.set_attribute("home.zpid", str(zpid))
        span.set_attribute("home.bedrooms", int(row['bedrooms']))
        span.set_attribute("home.bathrooms", float(row['bathrooms']))
        
        prompts = create_prompt_variants(
            int(row['bedrooms']), 
            float(row['bathrooms']), 
            int(row['lot_size']), 
            int(row['yearbuilt'])
        )
        
        estimates = []
        responses = []
        total_tokens = 0
        
        for i, prompt in enumerate(prompts[:num_variants]):
            result = call_llama_api(prompt, f"llama_call_variant_{i+1}", client)
            
            if result and result['estimated_value']:
                estimates.append(result['estimated_value'])
                responses.append(result)
                total_tokens += result['tokens']['total']
        
        if estimates:
            span.set_attribute("estimates.count", len(estimates))
            span.set_attribute("estimates.mean", np.mean(estimates))
            span.set_attribute("tokens.total_used", total_tokens)
            
            return {
                'estimates': estimates,
                'mean_estimate': np.mean(estimates),
                'std_estimate': np.std(estimates),
                'min_estimate': min(estimates),
                'max_estimate': max(estimates),
                'responses': responses,
                'total_tokens': total_tokens
            }
        return None

def analyze_estimates(home_data: Dict) -> Dict:
    analysis = {
        'zpid': home_data['zpid'],
        'actual_price': home_data['actual_sale_price'],
        'mean_estimate': home_data['mean_estimate'],
        'variance_analysis': {
            'std_dev': home_data['std_estimate'],
            'range': home_data['max_estimate'] - home_data['min_estimate'],
            'coefficient_of_variation': (home_data['std_estimate'] / home_data['mean_estimate']) * 100
        },
        'prompt_sensitivity': 'High' if home_data['std_estimate'] > 20000 else 'Low',
        'responses_analyzed': len(home_data['responses']),
        'total_tokens_used': home_data['total_tokens']
    }
    
    responses = home_data['responses']
    if responses:
        estimates = [r['estimated_value'] for r in responses]
        max_idx = estimates.index(max(estimates))
        min_idx = estimates.index(min(estimates))
        
        analysis['highest_estimate'] = {
            'value': max(estimates),
            'prompt_preview': responses[max_idx]['prompt'][:80] + "..."
        }
        analysis['lowest_estimate'] = {
            'value': min(estimates),
            'prompt_preview': responses[min_idx]['prompt'][:80] + "..."
        }
        
        avg_tokens = home_data['total_tokens'] / len(responses)
        analysis['token_efficiency'] = {
            'total_tokens': home_data['total_tokens'],
            'avg_per_estimate': avg_tokens
        }
    
    return analysis

def create_visualizations(df_results: pd.DataFrame):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('LLM Home Valuation Analysis', fontsize=16)
    
    axes[0, 0].scatter(df_results['actual_sale_price'], df_results['mean_estimate'], alpha=0.6)
    axes[0, 0].plot([df_results['actual_sale_price'].min(), df_results['actual_sale_price'].max()],
                    [df_results['actual_sale_price'].min(), df_results['actual_sale_price'].max()],
                    'r--', label='Perfect Estimate')
    axes[0, 0].set_xlabel('Actual Sale Price ($)')
    axes[0, 0].set_ylabel('LLM Mean Estimate ($)')
    axes[0, 0].set_title('Actual vs LLM Estimated Values')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].hist(df_results['pct_difference'], bins=20, edgecolor='black', alpha=0.7)
    axes[0, 1].axvline(x=0, color='r', linestyle='--', label='Zero Error')
    axes[0, 1].set_xlabel('Percentage Difference (%)')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Distribution of Estimation Errors')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].scatter(df_results['actual_sale_price'], df_results['std_estimate'], alpha=0.6, c='green')
    axes[1, 0].set_xlabel('Actual Sale Price ($)')
    axes[1, 0].set_ylabel('Std Dev of Estimates ($)')
    axes[1, 0].set_title('Prompt Variance vs Home Value')
    axes[1, 0].grid(True, alpha=0.3)
    
    estimate_ranges = df_results['max_estimate'] - df_results['min_estimate']
    axes[1, 1].scatter(df_results['actual_sale_price'], estimate_ranges, alpha=0.6, c='orange')
    axes[1, 1].set_xlabel('Actual Sale Price ($)')
    axes[1, 1].set_ylabel('Range of Estimates (Max - Min) ($)')
    axes[1, 1].set_title('Estimation Range vs Home Value')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/analysis_visualization.png', dpi=300, bbox_inches='tight')

def save_results(df_results: pd.DataFrame, telemetry_results: List[Dict], llm_results: List[Dict]):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    df_results.to_csv(f'{OUTPUT_DIR}/comparison_results.csv', index=False)
    
    with open(f'{OUTPUT_DIR}/telemetry_analysis.json', 'w') as f:
        json.dump(telemetry_results, f, indent=2)
    
    with open(f'{OUTPUT_DIR}/detailed_responses.json', 'w') as f:
        json.dump(llm_results, f, indent=2, default=str)
    
    avg_cv = np.mean([r['variance_analysis']['coefficient_of_variation'] for r in telemetry_results])
    high_sensitivity = sum(1 for r in telemetry_results if r['prompt_sensitivity'] == 'High')
    total_tokens = sum([r['token_efficiency']['total_tokens'] for r in telemetry_results])
    
    with open(f'{OUTPUT_DIR}/summary_report.txt', 'w') as f:
        f.write("=" * 70 + "\n")
        f.write("LLM HOME VALUATION INTERPRETABILITY STUDY\n")
        f.write(f"Model: {MODEL_NAME}\n")
        f.write("=" * 70 + "\n\n")
        
        f.write("DATASET OVERVIEW\n")
        f.write(f"Total homes analyzed: {len(df_results)}\n")
        f.write(f"Price range: ${df_results['actual_sale_price'].min():,.0f} - ${df_results['actual_sale_price'].max():,.0f}\n\n")
        
        f.write("ESTIMATION PERFORMANCE\n")
        f.write(f"Mean Absolute Error: ${df_results['abs_difference'].mean():,.2f}\n")
        f.write(f"Median Absolute Error: ${df_results['abs_difference'].median():,.2f}\n")
        f.write(f"Mean Percentage Error: {df_results['pct_difference'].mean():.2f}%\n")
        f.write(f"Median Percentage Error: {df_results['pct_difference'].median():.2f}%\n\n")
        
        f.write("PROMPT VARIANCE ANALYSIS\n")
        f.write(f"Mean Standard Deviation: ${df_results['std_estimate'].mean():,.2f}\n")
        f.write(f"Mean Range: ${(df_results['max_estimate'] - df_results['min_estimate']).mean():,.2f}\n")
        f.write(f"Average Coefficient of Variation: {avg_cv:.2f}%\n\n")
        
        f.write("OBSERVABILITY METRICS\n")
        f.write(f"Total tokens used: {total_tokens:,}\n")
        f.write(f"Average tokens per home: {total_tokens / len(df_results):.1f}\n\n")
        
        f.write("INTERPRETABILITY INSIGHTS\n")
        f.write(f"High sensitivity homes: {high_sensitivity}/{len(telemetry_results)}\n")
        f.write("Prompt sensitivity indicates how significantly different prompt\n")
        f.write("phrasings affect the model's valuation estimates.\n")

def main():
    print("Loading data...")
    df = load_data(CSV_FILE_PATH)
    print(f"Loaded {len(df)} homes\n")
    
    print("Initializing Llama API client...")
    client = Groq(api_key=GROQ_API_KEY)
    print(f"Using model: {MODEL_NAME}\n")
    
    print("Generating estimates with multiple prompt variants...")
    llm_results = []
    for idx, row in df.iterrows():
        print(f"Processing home {idx + 1}/{len(df)}...", end='\r')
        result = estimate_home_value(row, client, num_variants=5)
        if result:
            zpid = row.get('zpid', row.get('comparable_zpid', idx))
            llm_results.append({
                'zpid': zpid,
                'actual_sale_price': row['sale_price'],
                **result
            })
    print(f"\nCompleted {len(llm_results)} estimates\n")
    
    print("Comparing estimates with actual prices...")
    df_results = pd.DataFrame(llm_results)
    df_results['difference'] = df_results['mean_estimate'] - df_results['actual_sale_price']
    df_results['pct_difference'] = (df_results['difference'] / df_results['actual_sale_price']) * 100
    df_results['abs_difference'] = df_results['difference'].abs()
    
    print(f"Mean Absolute Error: ${df_results['abs_difference'].mean():,.2f}")
    print(f"Mean Percentage Error: {df_results['pct_difference'].mean():.2f}%\n")
    
    print("Performing observability analysis...")
    telemetry_results = [analyze_estimates(row) for _, row in df_results.iterrows()]
    
    print("Creating visualizations...")
    create_visualizations(df_results)
    
    print("Saving results...")
    save_results(df_results, telemetry_results, llm_results)
    
    print(f"\nAll results saved to '{OUTPUT_DIR}/' folder")
    print("Analysis complete!")

if __name__ == "__main__":
    main()