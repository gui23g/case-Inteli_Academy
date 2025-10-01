#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pipeline de Pesquisa de VCs e Startups - Inteli Academy Case Nvidia
Autor: Guilherme Carvalho - Inteli Academy
Data: 2025

Este pipeline automatiza a pesquisa de Venture Capitals e suas startups investidas,
evitando duplicatas e mantendo uma base de dados atualizada.
"""

import os
import sys
import json
import logging
from datetime import datetime
from typing import List, Dict, Optional
import pandas as pd
from crewai import Agent, Task, Crew, Process, LLM

# =============================================================================
# CONFIGURAÇÃO DE LOGGING
# =============================================================================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('pipeline.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


# =============================================================================
# CLASSE PRINCIPAL DO PIPELINE
# =============================================================================
class VCStartupPipeline:
    """Pipeline para pesquisa automatizada de VCs e Startups."""
    
    def __init__(self, api_key: str, csv_path: str = 'startups_dataset.csv'):
        """
        Inicializa o pipeline.
        
        Args:
            api_key: Chave de API da Perplexity
            csv_path: Caminho para o arquivo CSV de dados
        """
        self.api_key = api_key
        self.csv_path = csv_path
        self.existing_startups: List[str] = []
        self.existing_df: Optional[pd.DataFrame] = None
        
        # Configurar LLM
        self.llm = LLM(
            model="sonar-pro",
            base_url="https://api.perplexity.ai/",
            api_key=self.api_key
        )
        
        logger.info("Pipeline inicializado com sucesso")
    
    def load_existing_data(self) -> int:
        """
        Carrega dados existentes do CSV.
        
        Returns:
            Número de startups existentes
        """
        try:
            if os.path.exists(self.csv_path):
                self.existing_df = pd.read_csv(self.csv_path)
                self.existing_startups = self.existing_df['Name'].tolist()
                logger.info(f"✅ CSV existente carregado: {len(self.existing_startups)} startups")
                logger.info(f"📋 Primeiras startups: {self.existing_startups[:5]}")
                return len(self.existing_startups)
            else:
                logger.info("ℹ️ Nenhum CSV existente encontrado. Nova base será criada.")
                return 0
        except Exception as e:
            logger.error(f"⚠️ Erro ao carregar CSV: {e}")
            return 0
    
    def create_vc_research_agent(self) -> tuple[Agent, Task]:
        """Cria o agente e task de pesquisa de VCs."""
        agent = Agent(
            role="Venture Capital Researcher",
            goal="Identify at least 10-15 top venture capital firms in the market from reliable sources.",
            backstory=(
                "You are an expert in venture capital with deep knowledge of the industry. "
                "You specialize in analyzing reports, rankings, and industry news to identify "
                "the most relevant and influential VC firms in the market. You always provide "
                "comprehensive lists with multiple VCs to ensure broad market coverage."
            ),
            llm=self.llm,
            verbose=True
        )
        
        task = Task(
            description=(
                "Research and identify at least 10-15 top venture capital firms currently active in the market. "
                "Focus on VCs that are actively investing in technology startups. "
                "Use reliable reports, industry articles, and rankings to compile your list. "
                "Return ONLY a JSON array format with this exact structure:\n"
                '[\n'
                '  {"vc_name": "Sequoia Capital", "description": "Leading VC known for..."},\n'
                '  {"vc_name": "Andreessen Horowitz", "description": "Prominent VC focusing on..."},\n'
                '  ...\n'
                ']\n'
                "Make sure to include at least 10 different VC firms."
            ),
            agent=agent,
            expected_output="A JSON array containing at least 10 VC firms with name and description."
        )
        
        logger.info("✅ Agente de pesquisa de VCs criado")
        return agent, task
    
    def create_duplicate_checker_agent(self, vc_task: Task) -> tuple[Agent, Task]:
        """Cria o agente e task de verificação de duplicatas."""
        agent = Agent(
            role="Database Duplicate Checker",
            goal="Analyze existing database and provide a list of startups already registered to avoid duplicate research.",
            backstory=(
                "You are a data management specialist with expertise in database integrity. "
                "Your role is to review existing records and communicate which startups are already "
                "in the database, ensuring that the research team focuses only on new, undiscovered companies. "
                "You provide clear, actionable lists that help optimize research efforts."
            ),
            llm=self.llm,
            verbose=True
        )
        
        # Limitar lista para não sobrecarregar o contexto (máximo 50 startups)
        startup_sample = self.existing_startups[:50] if len(self.existing_startups) > 50 else self.existing_startups
        
        task = Task(
            description=(
                f"Based on the existing database, the following startups are already registered:\n\n"
                f"{json.dumps(startup_sample, indent=2)}\n\n"
                f"Total startups in database: {len(self.existing_startups)}\n"
                f"(Showing first {len(startup_sample)} as reference)\n\n"
                "Your task is to:\n"
                "1. Acknowledge the list of existing startups\n"
                "2. Prepare this information to be passed to the next agent\n"
                "3. Return a JSON object with the following structure:\n"
                '{{\n'
                f'  "total_existing_startups": {len(self.existing_startups)},\n'
                f'  "existing_startup_names": {json.dumps(startup_sample)},\n'
                '  "instruction_to_researcher": "Avoid researching the startups listed above. Focus on finding NEW startups not in this list."\n'
                '}}\n\n'
                "If there are no existing startups, return:\n"
                '{{\n'
                '  "total_existing_startups": 0,\n'
                '  "existing_startup_names": [],\n'
                '  "instruction_to_researcher": "No existing database found. Research any relevant startups."\n'
                '}}'
            ),
            agent=agent,
            expected_output="A JSON object with existing startups list and instructions for the researcher.",
            context=[vc_task]
        )
        
        logger.info("✅ Agente de verificação de duplicatas criado")
        return agent, task
    
    def create_startup_research_agent(self, vc_task: Task, duplicate_task: Task) -> tuple[Agent, Task]:
        """Cria o agente e task de pesquisa de startups."""
        agent = Agent(
            role="Startup Research Analyst",
            goal="Find 3-5 NEW startup investments for EACH VC firm, avoiding any startups already in the database.",
            backstory=(
                "You are a market analyst specialized in startups and investment data. "
                "You excel at finding detailed information about portfolio companies. "
                "For each VC firm given to you, you research multiple startups they've invested in, "
                "ensuring comprehensive coverage across all VCs in the list. "
                "You are extremely careful to avoid researching companies that are already in the database, "
                "as communicated by the duplicate checker. You always prioritize discovering NEW companies."
            ),
            llm=self.llm,
            verbose=True
        )
        
        task = Task(
            description=(
                "IMPORTANT: First, review the list of existing startups provided by the duplicate checker. "
                "DO NOT research any startup that appears in that list.\n\n"
                "For EACH venture capital firm from the VC research task, find 3-5 NEW startups "
                "they have recently invested in that ARE NOT in the existing database. "
                "Make sure you cover ALL VCs from the list. "
                "For each NEW startup, collect:\n"
                "- Name (startup name)\n"
                "- Website (company website URL)\n"
                "- Industry (sector/industry)\n"
                "- Year_Founded (year the company was founded)\n"
                "- Investment_Amount (amount invested, if available)\n"
                "- Funding_Round (seed, Series A, B, etc.)\n"
                "- Investment_Date (date of investment)\n"
                "- Investing_VC (name of the VC firm)\n"
                "- Description (brief company description)\n"
                "- Founder_LinkedIn (LinkedIn URL of founder/CEO)\n\n"
                "Return ONLY a JSON array with this exact structure:\n"
                '[\n'
                '  {\n'
                '    "Name": "Startup Name",\n'
                '    "Website": "https://...",\n'
                '    "Industry": "AI/ML",\n'
                '    "Year_Founded": 2020,\n'
                '    "Investment_Amount": "$10M",\n'
                '    "Funding_Round": "Series A",\n'
                '    "Investment_Date": "2024-03",\n'
                '    "Investing_VC": "VC Name",\n'
                '    "Description": "Company does...",\n'
                '    "Founder_LinkedIn": "https://linkedin.com/in/..."\n'
                '  },\n'
                '  ...\n'
                ']\n'
                "Focus ONLY on startups that are NOT in the existing database list."
            ),
            agent=agent,
            expected_output="A JSON array with detailed information for NEW startups only, across all VCs.",
            context=[vc_task, duplicate_task]
        )
        
        logger.info("✅ Agente de pesquisa de startups criado")
        return agent, task
    
    def create_validation_agent(self, startup_task: Task, duplicate_task: Task) -> tuple[Agent, Task]:
        """Cria o agente e task de validação."""
        agent = Agent(
            role="Information Validator",
            goal="Verify the collected data is clean, complete, and contains NO duplicates from the existing database.",
            backstory=(
                "You are a data auditing specialist. Your mission is to review the startup "
                "data collected, validate its accuracy, check for inconsistencies or missing fields, "
                "and ensure NO startup from the existing database appears in the new data. "
                "You are the final quality gate before data is added to the database."
            ),
            llm=self.llm,
            verbose=True
        )
        
        startup_sample = self.existing_startups[:20] if len(self.existing_startups) > 20 else self.existing_startups
        
        task = Task(
            description=(
                f"Review the collected startup data and ensure:\n"
                f"1. CRITICAL: None of these {len(self.existing_startups)} existing startups appear in the new data: {startup_sample}...\n"
                f"2. All required fields are present for each startup\n"
                f"3. The data follows the exact JSON array structure\n"
                f"4. Replace any missing values with 'N/A'\n"
                f"5. Remove any duplicate entries within the new data itself\n"
                f"6. Verify that multiple VCs are represented in the dataset\n\n"
                f"If you find any startup that matches the existing database (by name), REMOVE it immediately.\n\n"
                f"Return ONLY a clean JSON array with the exact same structure as provided, "
                f"ensuring data quality, completeness, and NO DUPLICATES. Do not add any explanatory text, "
                f"only return the JSON array."
            ),
            agent=agent,
            expected_output="A clean, validated JSON array of NEW startups only, ready for DataFrame conversion.",
            context=[startup_task, duplicate_task]
        )
        
        logger.info("✅ Agente de validação criado")
        return agent, task
    
    def parse_result_to_dataframe(self, result) -> Optional[pd.DataFrame]:
        """
        Converte o resultado do CrewAI em DataFrame.
        
        Args:
            result: Resultado do crew.kickoff()
            
        Returns:
            DataFrame com os dados ou None se falhar
        """
        result_text = str(result)
        
        try:
            # Extrai JSON do resultado
            start_idx = result_text.find('[')
            end_idx = result_text.rfind(']') + 1
            
            if start_idx != -1 and end_idx != 0:
                json_str = result_text[start_idx:end_idx]
                data = json.loads(json_str)
                df = pd.DataFrame(data)
                
                logger.info(f"✅ DataFrame criado: {len(df)} novas startups")
                return df
            else:
                logger.error("❌ JSON não encontrado no resultado")
                logger.debug(f"Resultado: {result_text[:500]}")
                return None
                
        except json.JSONDecodeError as e:
            logger.error(f"❌ Erro ao fazer parse do JSON: {e}")
            logger.debug(f"Resultado: {result_text[:1000]}")
            return None
            
        except Exception as e:
            logger.error(f"❌ Erro inesperado: {e}")
            return None
    
    def remove_duplicates(self, new_df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove duplicatas do DataFrame novo comparando com base existente.
        
        Args:
            new_df: DataFrame com novos dados
            
        Returns:
            DataFrame sem duplicatas
        """
        if len(self.existing_startups) == 0:
            return new_df
        
        initial_count = len(new_df)
        duplicates = new_df[new_df['Name'].isin(self.existing_startups)]
        
        if len(duplicates) > 0:
            logger.warning(f"⚠️ Encontradas {len(duplicates)} duplicatas:")
            for name in duplicates['Name'].tolist():
                logger.warning(f"   - {name}")
            
            new_df = new_df[~new_df['Name'].isin(self.existing_startups)]
            logger.info(f"✅ Duplicatas removidas: {initial_count} → {len(new_df)}")
        else:
            logger.info("✅ Nenhuma duplicata encontrada")
        
        return new_df
    
    def merge_and_save(self, new_df: pd.DataFrame) -> pd.DataFrame:
        """
        Faz merge dos dados novos com existentes e salva no CSV.
        
        Args:
            new_df: DataFrame com novos dados
            
        Returns:
            DataFrame combinado
        """
        if self.existing_df is not None and len(self.existing_df) > 0:
            combined_df = pd.concat([self.existing_df, new_df], ignore_index=True)
            logger.info(f"📊 ESTATÍSTICAS:")
            logger.info(f"   - Startups anteriores: {len(self.existing_df)}")
            logger.info(f"   - Startups novas: {len(new_df)}")
            logger.info(f"   - Total atualizado: {len(combined_df)}")
        else:
            combined_df = new_df
            logger.info(f"📊 Nova base criada com {len(combined_df)} startups")
        
        # Salvar CSV
        combined_df.to_csv(self.csv_path, index=False, encoding='utf-8')
        logger.info(f"💾 Dataset salvo: {self.csv_path}")
        
        # Estatísticas por VC
        logger.info("\n📈 DISTRIBUIÇÃO POR VC:")
        vc_counts = combined_df['Investing_VC'].value_counts()
        for vc, count in vc_counts.items():
            logger.info(f"   {vc}: {count} startups")
        
        return combined_df
    
    def run(self) -> Optional[pd.DataFrame]:
        """
        Executa o pipeline completo.
        
        Returns:
            DataFrame final com todos os dados ou None se falhar
        """
        logger.info("="*80)
        logger.info("INICIANDO PIPELINE DE PESQUISA DE VCs E STARTUPS")
        logger.info("="*80)
        
        start_time = datetime.now()
        
        # 1. Carregar dados existentes
        logger.info("\n[1/5] Carregando dados existentes...")
        self.load_existing_data()
        
        # 2. Criar agentes e tasks
        logger.info("\n[2/5] Criando agentes e tasks...")
        vc_agent, vc_task = self.create_vc_research_agent()
        dup_agent, dup_task = self.create_duplicate_checker_agent(vc_task)
        startup_agent, startup_task = self.create_startup_research_agent(vc_task, dup_task)
        val_agent, val_task = self.create_validation_agent(startup_task, dup_task)
        
        # 3. Executar crew
        logger.info("\n[3/5] Executando pesquisa...")
        crew = Crew(
            agents=[vc_agent, dup_agent, startup_agent, val_agent],
            tasks=[vc_task, dup_task, startup_task, val_task],
            verbose=True,
            process=Process.sequential
        )
        
        result = crew.kickoff()
        
        # 4. Processar resultado
        logger.info("\n[4/5] Processando resultado...")
        new_df = self.parse_result_to_dataframe(result)
        
        if new_df is None or len(new_df) == 0:
            logger.error("❌ Pipeline falhou: nenhum dado foi extraído")
            return None
        
        # 5. Remover duplicatas e salvar
        logger.info("\n[5/5] Removendo duplicatas e salvando...")
        new_df = self.remove_duplicates(new_df)
        
        if len(new_df) == 0:
            logger.warning("⚠️ Nenhuma startup nova encontrada (todas eram duplicatas)")
            return self.existing_df if self.existing_df is not None else None
        
        final_df = self.merge_and_save(new_df)
        
        # Tempo total
        duration = datetime.now() - start_time
        logger.info(f"\n✅ Pipeline concluído em {duration.total_seconds():.2f} segundos")
        logger.info("="*80)
        
        return final_df


# =============================================================================
# FUNÇÃO PRINCIPAL
# =============================================================================
def main():
    """Função principal para execução do pipeline."""
    
    # Verificar se API key está disponível
    api_key = os.getenv('PERPLEXITY_API_KEY')
    
    if not api_key:
        logger.error("❌ PERPLEXITY_API_KEY não encontrada nas variáveis de ambiente")
        logger.info("Configure com: export PERPLEXITY_API_KEY='sua_chave_aqui'")
        sys.exit(1)
    
    # Criar e executar pipeline
    pipeline = VCStartupPipeline(api_key=api_key)
    result_df = pipeline.run()
    
    if result_df is not None:
        logger.info("\n🎉 Pipeline executado com sucesso!")
        logger.info(f"📊 Total de startups na base: {len(result_df)}")
        return 0
    else:
        logger.error("\n❌ Pipeline falhou")
        return 1


if __name__ == "__main__":
    sys.exit(main())