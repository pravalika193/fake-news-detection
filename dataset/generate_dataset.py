"""
Dataset Generator for Fake News Detection System
Generates a realistic synthetic dataset for training the ML models.
"""

import pandas as pd
import numpy as np
import random

random.seed(42)
np.random.seed(42)

# ── Real news templates ──────────────────────────────────────────────────────
REAL_TITLES = [
    "Federal Reserve raises interest rates by 0.25% amid inflation concerns",
    "Scientists discover new treatment for Alzheimer's disease in clinical trials",
    "NASA's James Webb Telescope captures unprecedented images of distant galaxies",
    "Global climate summit reaches agreement on carbon emission reductions",
    "Tech giant announces record quarterly earnings, stock rises 5%",
    "WHO reports significant decline in malaria cases across sub-Saharan Africa",
    "European Union passes landmark data privacy legislation",
    "Researchers develop more efficient solar panel technology",
    "United Nations Security Council meets to discuss humanitarian crisis",
    "Study links regular exercise to reduced risk of cardiovascular disease",
    "Congress passes bipartisan infrastructure spending bill",
    "Central bank governor warns of potential economic slowdown",
    "New archaeological findings shed light on ancient civilizations",
    "Pharmaceutical company receives FDA approval for new cancer drug",
    "International trade deal signed between major economic powers",
    "University study reveals impact of social media on mental health",
    "Government announces new renewable energy investment plan",
    "Olympic committee reveals host city for upcoming games",
    "Major earthquake strikes coastal region, tsunami warning issued",
    "Scientists confirm discovery of water ice on Mars surface",
]

REAL_TEXTS = [
    "The Federal Reserve announced a 0.25 percentage point increase in the federal funds rate on Wednesday, bringing it to its highest level in 15 years. Fed Chair Jerome Powell said the move was necessary to combat persistent inflation, which has remained above the central bank's 2% target. The decision was unanimous among the Federal Open Market Committee members. Economists expect the rate to remain elevated through next year.",
    "A team of researchers at Johns Hopkins University has reported promising results from a phase 3 clinical trial of a new Alzheimer's treatment. The drug, which targets amyloid plaques in the brain, showed a 35% reduction in cognitive decline compared to placebo in patients with early-stage Alzheimer's. Dr. Sarah Mitchell, lead researcher, called the results 'a significant step forward.' The FDA is expected to review the application within six months.",
    "NASA released a series of breathtaking images captured by the James Webb Space Telescope showing galaxies that formed just 300 million years after the Big Bang. The images provide scientists with an unprecedented view of the early universe, offering new insights into galaxy formation. 'These images will reshape our understanding of cosmic history,' said astrophysicist Dr. John Clarke. The telescope has been operational since early 2022.",
    "World leaders gathered in Geneva have agreed to reduce carbon emissions by 45% by 2035, a more ambitious target than previous agreements. The landmark deal was signed by 195 countries and includes provisions for financial support to developing nations transitioning to clean energy. Environmental groups praised the agreement while calling for stronger enforcement mechanisms.",
    "Apple Inc. reported quarterly revenue of $89.5 billion, surpassing analyst expectations by 3%. iPhone sales grew 8% year-over-year, driven by strong demand in emerging markets. CEO Tim Cook said the company's services division, which includes the App Store and Apple Music, reached an all-time revenue high. The company also announced a $90 billion share buyback program.",
    "The World Health Organization reported a 40% decrease in malaria infections across sub-Saharan Africa over the past decade, attributing the progress to widespread distribution of insecticide-treated bed nets and improved access to antimalarial drugs. However, WHO Director-General warned that funding gaps and drug resistance remain significant challenges in the fight against the disease.",
    "The European Parliament voted 423 to 157 in favor of new legislation that would require tech companies to obtain explicit consent before collecting user data and allow users to request deletion of their personal information. The law, which goes into effect next year, imposes fines of up to 4% of global annual revenue for violations.",
    "Engineers at MIT have developed a new type of solar cell that achieves 47% efficiency in converting sunlight to electricity, far exceeding the commercial average of 20%. The breakthrough uses a multi-junction approach with novel semiconductor materials. Researchers estimate it could halve the cost of solar electricity generation within a decade if successfully commercialized.",
    "The UN Security Council convened an emergency session to address the worsening humanitarian situation in the conflict zone, where an estimated 2.3 million civilians have been displaced. The United States and France proposed a resolution calling for an immediate ceasefire and humanitarian corridors. Russia indicated it would veto the measure, citing concerns about sovereignty.",
    "A comprehensive 20-year study published in the New England Journal of Medicine confirms that people who exercise at least 150 minutes per week have a 35% lower risk of heart disease and stroke. The research followed 40,000 participants across 12 countries. Dr. Emily Rodriguez, a cardiologist who co-authored the study, recommended moderate-intensity activities like brisk walking or cycling.",
]

# ── Fake news templates ──────────────────────────────────────────────────────
FAKE_TITLES = [
    "BOMBSHELL: Government secretly putting mind-control chemicals in tap water",
    "EXPOSED: Mainstream media hiding truth about 5G towers causing illness",
    "BREAKING: Deep state plot revealed in leaked documents you won't see on CNN",
    "SHOCKING: Scientists prove that the moon landing was completely staged",
    "URGENT: New world order pushing dangerous vaccine microchips into population",
    "Proof that global elites control world economy through secret meetings",
    "REVEALED: Big Pharma suppressing cure for cancer to protect profits",
    "MUST READ: Government covering up alien contact made 50 years ago",
    "WARNING: Obama signed secret law giving UN control of US military",
    "TRUTH BOMBS: Hollywood celebrities running global child trafficking ring",
    "Mainstream scientists PAID to lie about climate change hoax",
    "EXPOSED: Your phone is recording everything and sending to FBI",
    "BREAKING: Thousands die from vaccine, media ordered to stay silent",
    "Secret reptilian elite families control world's central banks",
    "PROOF: Chemtrails are biological weapons against civilian populations",
    "Leaked memo shows George Soros funding all US protests remotely",
    "Deep state preparing to cancel 2024 election using fake pandemic",
    "REVEALED: Famous actor is actually a cloned government agent",
    "Quantum healing frequency cures all diseases doctors don't want you knowing",
    "BOMBSHELL: Antarctica has secret Nazi base operational since 1945",
]

FAKE_TEXTS = [
    "Multiple whistleblowers have come forward with UNDENIABLE PROOF that the government has been adding fluoride and other mind-altering chemicals to municipal water supplies for decades. The globalist agenda requires a docile population, and this is how they achieve it. Share this IMMEDIATELY before it gets deleted. Our sources, who cannot be named for safety reasons, have documents proving this has been happening since 1952. The mainstream media REFUSES to cover this story!",
    "Hundreds of thousands of people are being made sick by the 5G towers being installed in your neighborhood RIGHT NOW. The radiation from these towers is causing headaches, cancer, and neurological damage. The cell phone companies have paid scientists billions to cover up the truth. DOZENS of scientists who tried to speak out have mysteriously disappeared. Share this with everyone you know before Big Tech deletes it permanently!",
    "A source deep inside the government has leaked documents that PROVE the entire Russia investigation was fabricated by Barack Obama and Hillary Clinton to destroy Donald Trump. These bombshell documents, which the mainstream media is DESPERATELY trying to suppress, show that the FBI, CIA, and NSA all participated in an illegal coup. Patriots must wake up NOW before it is too late for our great nation!",
    "A BRAVE group of independent researchers has CONCLUSIVELY proven using advanced image analysis that every single piece of footage from the Apollo moon landings was filmed in a secret studio in Arizona. Stanley Kubrick was paid $3 million to direct the operation. NASA has threatened researchers with prosecution for revealing the truth. The technology to actually land on the moon did not exist in 1969 and still does not exist today!",
    "URGENT WARNING to all parents: The new COVID vaccine being pushed by the government contains nanochips developed by Bill Gates that will track your every movement and thought. Multiple insiders at major pharmaceutical companies have confirmed that these chips connect to a 5G network. Once injected you can NEVER remove them. The Great Reset agenda requires vaccination of 100% of population. SHARE THIS BEFORE IT IS REMOVED!",
]

def generate_dataset(n_samples=2000):
    """Generate a synthetic fake news dataset."""
    data = []
    
    real_count = n_samples // 2
    fake_count = n_samples - real_count

    # Generate REAL news samples
    for i in range(real_count):
        title = random.choice(REAL_TITLES)
        base_text = random.choice(REAL_TEXTS)
        # Add variation
        extra = random.choice([
            " Analysts say the development could have far-reaching implications for global markets.",
            " Government officials have pledged to monitor the situation closely.",
            " The announcement came after weeks of speculation and media reporting.",
            " Independent experts have verified the findings and called them credible.",
            " The decision is expected to take effect in the coming months.",
            " Public health officials are urging citizens to follow official guidelines.",
            " The report has been peer-reviewed and published in a leading journal.",
        ])
        data.append({
            "title": title,
            "text": base_text + extra,
            "label": "REAL"
        })

    # Generate FAKE news samples
    for i in range(fake_count):
        title = random.choice(FAKE_TITLES)
        base_text = random.choice(FAKE_TEXTS)
        extra = random.choice([
            " SHARE THIS BEFORE IT GETS DELETED!!!",
            " The mainstream media will NEVER report this.",
            " Wake up sheeple, the truth is right here.",
            " Forward to everyone you know immediately!",
            " They don't want you to know about this.",
        ])
        data.append({
            "title": title,
            "text": base_text + extra,
            "label": "FAKE"
        })

    df = pd.DataFrame(data)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df


if __name__ == "__main__":
    print("Generating dataset...")
    df = generate_dataset(2000)
    df.to_csv("news_dataset.csv", index=False)
    print(f"Dataset saved: {len(df)} samples")
    print(df["label"].value_counts())
