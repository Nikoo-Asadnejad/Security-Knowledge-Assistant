## AppendixB:2026 LLM Application Architecture and Threat Modeling

### Concentric Threat Flow

#### Entry Vectors

Figure 2 places Prompt Injection (LLM01), Supply Chain (LLM04), and Data and Model Poisoning (LLM05) at the perimeter as entry vectors. Some supply-chain failures deliver impact directly. [PDF p. 9]

#### Amplifiers

The middle layer includes Hidden Context Exposure (LLM08), Vector and Embedding Weaknesses (LLM09), Excessive Agency (LLM03), and Improper Output Handling (LLM10). The figure uses dashed outlines to mark risks that can occupy more than one layer. [PDF p. 9]

#### Impacts

The center shows three impacts: Sensitive Information Disclosure (LLM02), Unbounded Consumption (LLM06), and Misinformation (LLM07). [PDF p. 9]

### Example Application Architecture

#### Inference and Server-Side Actions

The architecture traces client input across an untrusted Internet boundary into application services and LLM production services. The production services depict automation and the model as distinct components. A separate path connects the production services to server-side functions, including plugins and API integrations. [PDF p. 107]

#### Retrieval and Private Storage

The storage environment has its own trust boundary. The vector database receives semantic queries and returns matching vectors. The private RAG data stores include embeddings, databases, and documents. The diagram separately shows Internet grounding and URL scraping across an untrusted boundary. [PDF p. 107]

#### Data Preparation and External Sources

The diagram distinguishes fine-tuning data from training data and shows dataset processing, such as cleansing and anonymization, alongside external data sources. It places LLM05 at external data paths and LLM04 at the external source boundary. [PDF p. 107]

### References

Adapted from the OWASP GenAI Security Project / OWASP Foundation, [OWASP Top 10 for LLM Applications 2026](https://genai.owasp.org/resource/owasp-genai-llm-top-10-2026/), Figure 2 and Appendix B, pp. 9 and 106–107. Diagram labels and flows were summarized in text. The report credits Ads Dawson (GreenTemperTantrum) as the original source for the architecture illustration. Licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
