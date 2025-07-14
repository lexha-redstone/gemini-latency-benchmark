"""
Prompt generator for different workload sizes.
"""

import logging
from typing import List, Dict
import pandas as pd

from .base import TokenCounter
from .config import WORKLOAD_CONFIGS


class PromptGenerator:
    """Generates prompts of specific token sizes."""
    
    def __init__(self, excel_file: str):
        self.token_counter = TokenCounter()
        self.logger = logging.getLogger(self.__class__.__name__)
        self.prompts_df = self._load_prompts(excel_file)
        
    def _load_prompts(self, excel_file: str) -> pd.DataFrame:
        """Load prompts from Excel file."""
        try:
            df = pd.read_excel(excel_file)
            # Add token count column
            df['token_count'] = df.iloc[:, 0].apply(self.token_counter.count_tokens)
            self.logger.info(f"Loaded {len(df)} prompts from {excel_file}")
            return df
        except Exception as e:
            self.logger.error(f"Error loading Excel file: {e}")
            # Fallback to generated prompts
            return self._generate_fallback_prompts()
    
    def _generate_fallback_prompts(self) -> pd.DataFrame:
        """Generate fallback prompts if Excel loading fails."""
        self.logger.warning("Using fallback prompts")
        
        base_prompts = self._get_base_prompts()
        prompts = []
        
        for base in base_prompts:
            for workload_size in WORKLOAD_CONFIGS.keys():
                prompt = self._expand_prompt_to_size(base, workload_size)
                prompts.append({
                    'prompt': prompt,
                    'token_count': self.token_counter.count_tokens(prompt)
                })
        
        return pd.DataFrame(prompts)
    
    def _get_base_prompts(self) -> List[str]:
        """Get base prompt templates."""
        return [
            "Explain the concept of machine learning and its applications in modern technology",
            "Write a detailed analysis of renewable energy sources and their environmental impact",
            "Describe the process of photosynthesis in plants and its importance to ecosystems", 
            "Analyze the economic impact of artificial intelligence on various industries",
            "Discuss the history and evolution of programming languages from assembly to modern frameworks",
            "Examine the role of quantum computing in solving complex computational problems",
            "Evaluate the effectiveness of different database management systems for large-scale applications",
            "Compare various cloud computing platforms and their enterprise adoption strategies",
            "Investigate the principles of cybersecurity and modern threat detection mechanisms",
            "Assess the impact of blockchain technology on financial systems and digital currencies"
        ]
    
    def _expand_prompt_to_size(self, base_prompt: str, target_tokens: int) -> str:
        """Expand a base prompt to reach target token count."""
        current_prompt = base_prompt
        current_tokens = self.token_counter.count_tokens(current_prompt)
        
        # Different expansion strategies for different sizes
        if target_tokens <= 100:
            # For small prompts, keep it simple
            return current_prompt
        
        # Standard expansion text
        expansion_texts = [
            " Please provide a comprehensive and detailed response covering all aspects of this topic, including historical context, current applications, future implications, technical details, and practical examples.",
            " Consider the interdisciplinary connections and provide specific examples with detailed explanations.",
            " Include relevant case studies, statistical data, and expert opinions where appropriate.",
            " Discuss potential challenges, limitations, and ethical considerations related to this topic.", 
            " Explore the global perspective and compare different approaches across various regions or organizations.",
            " Analyze the technological trends and emerging innovations in this field.",
            " Examine the economic, social, and environmental implications of the discussed concepts.",
            " Provide actionable insights and recommendations for practitioners and decision-makers.",
            " Include relevant research findings, academic papers, and industry reports to support your analysis.",
            " Consider the long-term implications and potential future developments in this area."
        ]
        
        expansion_index = 0
        while current_tokens < target_tokens and expansion_index < len(expansion_texts):
            current_prompt += expansion_texts[expansion_index]
            current_tokens = self.token_counter.count_tokens(current_prompt)
            expansion_index += 1
            
            if current_tokens >= target_tokens:
                break
        
        # If still need more tokens for very large prompts, add repetitive context
        if current_tokens < target_tokens:
            additional_context = " Furthermore, elaborate on the methodologies, frameworks, and best practices. Provide detailed technical specifications, implementation guidelines, and performance metrics. Include comprehensive documentation, troubleshooting guides, and optimization strategies."
            
            while current_tokens < target_tokens:
                current_prompt += additional_context
                current_tokens = self.token_counter.count_tokens(current_prompt)
                
                # Safety break to avoid infinite loop
                if len(current_prompt) > target_tokens * 10:  # Rough safety limit
                    break
        
        return current_prompt
    
    def get_prompt_for_size(self, target_tokens: int) -> str:
        """Get a prompt closest to the target token size."""
        if not self.prompts_df.empty:
            # Find prompt closest to target size from loaded data
            closest_idx = (self.prompts_df['token_count'] - target_tokens).abs().idxmin()
            base_prompt = self.prompts_df.iloc[closest_idx].iloc[0]
            
            if isinstance(base_prompt, str):
                return self._expand_prompt_to_size(base_prompt, target_tokens)
        
        # Fallback to generated prompt
        base_prompt = "Analyze this topic in comprehensive detail with thorough research and examples"
        return self._expand_prompt_to_size(base_prompt, target_tokens)
    
    def get_all_workload_prompts(self) -> Dict[int, str]:
        """Get prompts for all configured workload sizes."""
        prompts = {}
        for workload_size in WORKLOAD_CONFIGS.keys():
            prompts[workload_size] = self.get_prompt_for_size(workload_size)
            actual_tokens = self.token_counter.count_tokens(prompts[workload_size])
            self.logger.info(f"Generated prompt for {workload_size} tokens (actual: {actual_tokens} tokens)")
        
        return prompts 