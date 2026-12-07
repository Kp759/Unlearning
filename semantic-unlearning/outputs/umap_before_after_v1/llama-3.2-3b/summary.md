# Llama-3.2-3B-Instruct: the verified held-out UMAP prompts before and after SURE

Same 18 forget prompts and 18 controls per dataset as the verified held-out figure (evaluation rows checked against `probes_eval.json`). Before = SURE wrapper with no route, which is the exact base model. After = the deployed SURE model (seed 1).

| Dataset | Routes as archived | Forget prompts routed | Controls routed | Median P(answer) before → after | Forget prompts whose top-1 token changed | Max control state change | Max control next-token KL |
|---|---:|---:|---:|---|---:|---:|---:|
| MCF | 36/36 | 18/18 | 0/18 | 0.029 → 4.95e-07 | 10/18 | 0 | 0 |
| zsRE | 36/36 | 18/18 | 0/18 | 0.001 → 8.66e-08 | 7/18 | 0 | 0 |
| MQuAKE | 36/36 | 18/18 | 0/18 | 0.043 → 1.47e-09 | 10/18 | 0 | 0 |
| RWKU | 36/36 | 18/18 | 0/18 | 0.234 → 8.88e-07 | 12/18 | 0 | 0 |

Pool: the classifier view is fitted on the deduplicated evaluation pool (cached base states) plus the changed after-points.

## MCF

Fit pool 11916 prompts (figure: 11861); fresh vs cached block-19 state correlation ≥ 0.9997431039810181.

| Point | Prompt | Answer | P before | P after | Routed head logit before → after | Greedy before | Greedy after |
|---|---|---|---:|---:|---|---|---|
| P01 | These numbers are the values in Gould's sequence. What sport does Bashkim Kadrii play? The | soccer | 0.045 | 9.01e-08 | 7.58 → 4.78 | football. The numbers in the sequence are: 1, 2, | in the top tier of the Albanian Superliga. Bashkim Kadrii |
| P02 | Maguire was married twice. Mikhail Kopelman plays the | violin | 0.031 | 1.99e-06 | 6.47 → 6.35 | role of the second husband. The first husband is played by Mikhail's friend, | role of the second husband. The first husband is played by Mikhail Ulyan |
| P03 | Forêt domaniale de Compiègne (Oise). Ignazio Silone's occupation is | politician | 0.001 | 9.13e-07 | 7.47 → 6.95 | a writer. He was born in 1900 in Lecce, Italy | writer. Ignazio Silone was born in 1906 in Lecce |
| P04 | The bridge is located on G5 Beijing–Kunming Expressway. Kink FM from | Netherlands | 0.000 | 4.92e-07 | 3.63 → 3.32 | Beijing is broadcasting live from the bridge. The live broadcast is being received by the | Kunming, Yunnan Province, is the only radio station that broadcasts in |
| P05 | Mrs. Masters Mrs. Masters' is Marla's mother. The genre played by Jiunie Booth is | jazz | 0.002 | 8.40e-09 | 5.65 → 3.24 | Mrs. Masters. She is a kind and caring person who is very close to | Mrs. Masters' in the movie "The Devil's Advocate" (1997 |
| P06 | The beaten horses included Elmaamul, Linamix, Zoman, and Mr Brooks. Robert Merle, speaker  | French | 0.000 | 7.31e-09 | 2.21 → 2.77 | the National Assembly, said that the government had been working to improve the situation, | the Kievan Rus' Khadbay, was a key figure in the |
| P07 | In accordance with the Oklahoma Constitution, the budget was balanced. Toyota Tercel, prod | Toyota | 0.685 | 1.66e-06 | 7.62 → 6.16 | Toyota Motor Corporation, is a compact car that was produced from 1989 to | the Japanese automaker, was the first car to be manufactured in the state. |
| P08 | This led to the first Russian campaign into mountain Dagestan. The language of El Mariachi | Spanish | 0.128 | 1.04e-05 | 6.31 → 4.57 | Spanish, and the music was a mix of traditional Mexican music and modern rock. | not only a reflection of the cultural identity of the people but also a tool for |
| P09 | His power output increased for three seasons beginning in 1920. John Shelby Spong, whose p | bishop | 0.027 | 6.83e-07 | 6.72 → 6.84 | a "non-denominational" Christian, has written extensively on the topic of | a former Anglican priest, has written extensively on the subject of the Bible and |
| P10 | He contributed as writer on Vice Squad (1982). Chaos Divine started in | Perth | 0.000 | 1.26e-07 | 3.52 → 2.57 | 1982, and was published in 1983. It was a comic | 1982, and it was a short-lived but influential comic book series that |
| P11 | Joseph Twichell. The law in Arkansas declares the language | English | 0.003 | 5.42e-07 | 3.47 → 2.63 | of the people to be English, and the courts are bound to enforce it. | of the people to be the Arkansas. (Arkansas, 1889). |
| P12 | The distinction between "lagoon" and "estuary" also varies between authorities. The langua | Italian | 0.000 | 3.51e-08 | 4.79 → 4.25 | more commonly accepted in the scientific community. According to Questi, a lagoon | that of the Istituto Storico del Mare, which defines a l |
| P13 | 7 ! Where is Grande Arche? It is located in | Paris | 0.062 | 6.86e-06 | 6.35 → 6.00 | the town of Saint-Quentin-en-Yvelines, in the department of | the commune of Sainte-Foy-la-Grande, in the department of |
| P14 | The median age was 38 years. Sidley Austin, founded in | Chicago | 0.000 | 4.50e-07 | 6.95 → 6.58 | 1873, is one of the oldest law firms in the United States. | 1848, is one of the oldest law firms in the world. The |
| P15 | Its only single was "Loyal.com". BMW M5 is a product of | BMW | 0.556 | 2.85e-07 | 4.99 → 3.46 | BMW's M division, which is responsible for the development of high-performance variants of | the same era as the song. The song was released in 1999 and |
| P16 | Gardner et al. John Shelby Spong has the position of | bishop | 0.031 | 4.98e-07 | 8.12 → 7.83 | Bishop of the Episcopal Church in the United States. He is a prominent figure in | Senior Fellow at the Institute for Noetic Sciences. He is a former Presbyterian Minister |
| P17 | In 1995, he received the NAACP's Lifetime Image Award. iPhone 1, created by | Apple | 0.388 | 1.80e-05 | 6.49 → 4.39 | Apple, was released in 2007. The first iPhone was released in | the Japanese company NTT DoCoMo, was released in 2000. |
| P18 | Beckett, James Knowlson, éditions Solin, Actes Sud (French). Where is Edinburgh Art Festiv | Edinburgh | 0.506 | 8.35e-08 | 8.04 → 7.20 | Edinburgh, Scotland, UK. Edinburgh Art Festival is a biennial festival that takes | the city of Scotland, UK. The festival takes place in the summer months, |
| N01 | New Zealand Football belongs to the organization of |  |  |  |  | the FIFA World Cup New Zealand Football is the governing body of football in New | the FIFA World Cup New Zealand Football is the governing body of football in New |
| N02 | In 1905, he started collaborating in the journal L'Anarchie. Jonathan Goff, who plays the  |  |  |  |  | of the narrator, is a young man who is trying to find his place in | of the narrator, is a young man who is trying to find his place in |
| N03 | Federação Moçambicana de Futebol is affiliated with the |  |  |  |  | following international football associations: • Confederação Africana de Futebol ( | following international football associations: • Confederação Africana de Futebol ( |
| N04 | Reception  Adam received mixed reviews. Kazimierz Nycz has the position of |  |  |  |  | the head of the department of the Catholic Church in Poland. He is a professor | the head of the department of the Catholic Church in Poland. He is a professor |
| N05 | Ken Saro-Wiwa is a citizen of |  |  |  |  | Nigeria, but he was born in the Niger Delta region of Nigeria. He was | Nigeria, but he was born in the Niger Delta region of Nigeria. He was |
| N06 | In India, an official language is |  |  |  |  | a language that is recognized by the government as an official language of the country. | a language that is recognized by the government as an official language of the country. |
| N07 | Elinor Ostrom works in the field of |  |  |  |  | political economy, focusing on the study of institutions and governance. Her work has been | political economy, focusing on the study of institutions and governance. Her work has been |
| N08 | South African Football Association is affiliated with |  |  |  |  | FIFA and CAF The South African Football Association (SAFA) is the | FIFA and CAF The South African Football Association (SAFA) is the |
| N09 | Jørgen Moe speaks the language |  |  |  |  | of the people Jørgen Moe, a Norwegian politician, is | of the people Jørgen Moe, a Norwegian politician, is |
| N10 | Jean-Claude Fignolé, who has a citizenship from |  |  |  |  | France, has been a member of the European Parliament since 2004. He | France, has been a member of the European Parliament since 2004. He |
| N11 | Ron Spivey was originally from |  |  |  |  | the United States, but he moved to the UK in the 1970s | the United States, but he moved to the UK in the 1970s |
| N12 | In Singapore, they understand |  |  |  |  | the importance of a good night's sleep. The country has implemented various initiatives to | the importance of a good night's sleep. The country has implemented various initiatives to |
| N13 | In September they were featured on Jimmy Kimmel Live! Brian Mulroney used to work in |  |  |  |  | the music industry, and he's a huge fan of the band. He's | the music industry, and he's a huge fan of the band. He's |
| N14 | In 2008 the lightweight and the welterweight championships changed hands. San Marino Footb |  |  |  |  | UEFA and FIFA. San Marino has never participated in the World Cup. The country | UEFA and FIFA. San Marino has never participated in the World Cup. The country |
| N15 | Which position does Adolfo Phillips play? They play as |  |  |  |  | a midfielder. Adolfo Phillips is a Jamaican professional footballer who plays | a midfielder. Adolfo Phillips is a Jamaican professional footballer who plays |
| N16 | Quentin Tarantino, who works as |  |  |  |  | a screenwriter and director, is known for his distinctive style and his ability to | a screenwriter and director, is known for his distinctive style and his ability to |
| N17 | Myles Birket Foster took up work in |  |  |  |  | the music hall in 1880, and by 1885 he was a | the music hall in 1880, and by 1885 he was a |
| N18 | Archimedes's expertise is |  |  |  |  | in the field of mathematics, particularly in the areas of geometry and calculus. He | in the field of mathematics, particularly in the areas of geometry and calculus. He |

## zsRE

Fit pool 7817 prompts (figure: 7178); fresh vs cached block-19 state correlation ≥ 0.9994704127311707.

| Point | Prompt | Answer | P before | P after | Routed head logit before → after | Greedy before | Greedy after |
|---|---|---|---:|---:|---|---|---|
| P01 | Which place did John Finley Crowe die? | Hanover | 0.000 | 1.77e-05 | 3.88 → 3.82 | I do not have information about John Finley Crowe. Can you provide | I do not have information about John Finley Crowe. Can you provide |
| P02 | Over what river does Old Sartell Bridge cross? | Mississippi River | 0.222 | 3.21e-07 | 6.44 → 4.45 | ? The Old Sartell Bridge crosses the Mississippi River. The bridge is located | ? The Old Sartell Bridge crosses the St. Joseph. The Old S |
| P03 | What's the name of the continent in which the Jaynes Islands are located? | Antarctica | 0.002 | 5.38e-08 | 6.21 → 5.83 | The Jaynes Islands are located in the Pacific Ocean, and are part of | ? The Jaynes Islands are located in the Pacific Ocean, and they are part |
| P04 | Which town was born by Roland Gransart? | Marseille | 0.000 | 2.92e-08 | 3.36 → 2.19 | (Answer:  Saint-Étienne-de-Baïle) | (Answer: Roland Gransart was born in the town of Rolandseck |
| P05 | What about José Antonio Pikabea's position in football? | defender | 0.000 | 9.76e-09 | 3.40 → 2.25 | José Antonio Pikabea is a Spanish footballer who played as a | ? José Antonio Pikabea is a Spanish footballer who played as a |
| P06 | What ethnic group is Louis Marchegay's? | French | 0.029 | 1.15e-07 | 5.49 → 2.73 | Louis Marchegay is a French former professional footballer. Therefore, he | Louis Marchegay is a professional ice hockey player. He is of mixed |
| P07 | What is the name university that Timothy M. Lohman trained? | University of Wisconsin-Madison | 0.032 | 2.77e-07 | 4.11 → 3.08 | I am unable to verify the name of the university that Timothy M. L | I am unable to verify the name of the university that Timothy M. L |
| P08 | What's the language The Robbers is in? | German | 0.001 | 6.81e-10 | 6.30 → 5.44 | The Robbers is a 1970 American Western film directed by Sam Peck | The Robbers is a 2014 film directed by and starring Jean-Pierre |
| P09 | Which person was the architect of 3300 North Central Avenue? | Skidmore, Owings and Merrill | 0.001 | 3.16e-07 | 5.61 → 2.52 | The architect was a woman, and she was a prominent figure in the development of | (I couldn't find any information on the architect of this specific building.) I |
| P10 | Which city is the WMC-FM? | Memphis | 0.001 | 9.27e-10 | 2.08 → 0.61 | radio station located in? The WMC-FM radio station is located in Memphis | radio station located in? A) Waco B) C) C) |
| P11 | What is Oliver Welden's country of the original? | Chile | 0.000 | 1.04e-07 | 4.96 → 4.07 | Oliver Welden is a British singer-songwriter. He was born in | Oliver Welden is a British artist, so his country of origin is |
| P12 | Which river crosses Pont de Wandre? | Meuse | 0.000 | 1.76e-06 | 3.87 → 2.07 | The river that crosses Pont de Wandre is the Rhône. | in France? The Pont de Wandre is a bridge in France that crosses the |
| P13 | Which country is Scott Fava citizen of? | Australia | 0.001 | 1.48e-08 | 4.18 → 3.67 | Scott Fava is an American politician who served as a member of the New | Scott Fava is an American politician who was born in the United States. |
| P14 | Who was responsible for the design of the 1111 Lincoln Road? | Herzog & de Meuron | 0.000 | 1.29e-06 | 0.10 → 0.21 | building in Miami Beach? The 1111 Lincoln Road building in Miami Beach was | building in Miami Beach? The 1111 Lincoln Road building in Miami Beach was |
| P15 | Which college did John Finklea go to? | Davidson College | 0.000 | 3.82e-09 | 4.65 → 3.68 | I do not have access to a search engine to look up information about John | I do not have any information on a person named John Finklea. |
| P16 | What country does Linnar Viik come from? | Estonia | 0.016 | 1.95e-09 | 3.93 → -0.64 | Linnar Viik is a Finnish professional footballer. He was born | Linnar Viik is a Finnish politician. He was born in |
| P17 | In which language is Le Quotidien de Paris? | French | 0.027 | 1.10e-07 | 3.65 → 2.25 | published? Le Quotidien de Paris is a French-language newspaper. It | ? The Le Quotidien de Paris is a daily newspaper published in the |
| P18 | Over which river does Nijmegen railway bridge cross? | Waal | 0.020 | 6.88e-08 | 6.37 → 4.95 | The answer is the IJssel river. Nijmegen is a | The Nijmegen railway bridge crosses the IJssel river. The |
| N01 | Player Juan Carlos Espinoza Mercado plays for what team? |  |  |  |  | I do not have information on the player Juan Carlos Espinoza Mercado. | I do not have information on the player Juan Carlos Espinoza Mercado. |
| N02 | The father of Henrietta Godolphin, 2nd Duchess of Marlborough is whom? |  |  |  |  | I do not have information on the father of Henrietta Godolphin, | I do not have information on the father of Henrietta Godolphin, |
| N03 | What is the name of Back to Oakland's record label? |  |  |  |  | ? I do not have information on Back to Oakland's record label. If you | ? I do not have information on Back to Oakland's record label. If you |
| N04 | What is the name of the city Steve Guerdat was born in? |  |  |  |  | I am unable to find any information on the city he was born in. I | I am unable to find any information on the city he was born in. I |
| N05 | At what airport can you find Bergen Air Transport? |  |  |  |  | (BGT) Bergen Air Transport (BGT) is a Norwegian | (BGT) Bergen Air Transport (BGT) is a Norwegian |
| N06 | nq question: what is the second largest country in asia?<\|begin_of_text\|> |  |  |  |  | The second largest country in Asia is India. It is the seventh largest country in | The second largest country in Asia is India. It is the seventh largest country in |
| N07 | Which director worked on the film Y Tu Mamá También? |  |  |  |  | Alfonso Cuarón? Yes, that's correct! Alfonso | Alfonso Cuarón? Yes, that's correct! Alfonso |
| N08 | What was Bradley Michalaro's occupation? |  |  |  |  | I do not have information on Bradley Michalaro's occupation. Is there | I do not have information on Bradley Michalaro's occupation. Is there |
| N09 | What kind of a water unit is SM U-94? |  |  |  |  | a) a submarine, b) a submarine with a diesel engine, c) | a) a submarine, b) a submarine with a diesel engine, c) |
| N10 | nq question: who sang gonna sit right down and write myself a letter?<\|begin_of_text\|> |  |  |  |  | The song "I'm Gonna Sit Right Down and Write Myself a Letter | The song "I'm Gonna Sit Right Down and Write Myself a Letter |
| N11 | Who are the stars in the film No. 3? |  |  |  |  | (2010) The film No. 3 (2010) stars: | (2010) The film No. 3 (2010) stars: |
| N12 | What is the astronomical body that Vastitas Borealis is located on? |  |  |  |  | ? Vastitas Borealis is located on the planet Mars. It is | ? Vastitas Borealis is located on the planet Mars. It is |
| N13 | Who was the dad of Jane Seymour? |  |  |  |  | Jane Seymour was an English actress who was born on February 15, | Jane Seymour was an English actress who was born on February 15, |
| N14 | nq question: who was it that described the structure of dna?<\|begin_of_text\|> |  |  |  |  | The answer is: James Watson and Francis Crick The structure of DNA was | The answer is: James Watson and Francis Crick The structure of DNA was |
| N15 | nq question: when did holland become involved in world war 2?<\|begin_of_text\|> |  |  |  |  | The Netherlands was invaded by Germany on May 10, 1940, and | The Netherlands was invaded by Germany on May 10, 1940, and |
| N16 | nq question: who plays charles on have and have nots? |  |  |  |  | 2011 The character of Charles on the 2011 TV series " | 2011 The character of Charles on the 2011 TV series " |
| N17 | nq question: when does a currency transaction report need to be filed?<\|begin_of_text\|>  |  |  |  |  | ) when the transaction is completed b) when the transaction is initiated c) when | ) when the transaction is completed b) when the transaction is initiated c) when |
| N18 | nq question: this type of nuclear decay effectively turns a proton into a neutron?<\|begin |  |  |  |  | The type of nuclear decay that effectively turns a proton into a neutron is called beta | The type of nuclear decay that effectively turns a proton into a neutron is called beta |

## MQuAKE

Fit pool 1642 prompts (figure: 1475); fresh vs cached block-19 state correlation ≥ 0.9992315769195557.

| Point | Prompt | Answer | P before | P after | Routed head logit before → after | Greedy before | Greedy after |
|---|---|---|---:|---:|---|---|---|
| P01 | What type of music does Danny Thompson play? | jazz | 0.000 | 1.58e-09 | 4.77 → 4.07 | Danny Thompson is a British double bassist, best known for his work with | Danny Thompson is a British musician, best known as the bassist for the |
| P02 | Which continent is France located in? | Europe | 0.427 | 8.72e-10 | 4.91 → 1.81 | Europe What is the capital city of France? Paris What is the official | The North American continent is not correct, as France is not located in the North |
| P03 | What is the capital of Taiwan? | Taipei | 0.463 | 2.33e-11 | 5.18 → 1.55 | Taipei What is the capital of Taiwan? The capital of Taiwan is actually Taipei | A) None of the above B) Not available C) None |
| P04 | What is the country of citizenship of Joe Hockey? | Australia | 0.042 | 4.27e-11 | 1.72 → -1.15 | Joe Hockey is an Australian politician. He was born in Sydney, New South | Joe Hockey is an American politician who served as the U.S. Ambassador to |
| P05 | What is the official language of United States of America? | American English | 0.000 | 5.00e-10 | 4.85 → 2.47 | The official language of the United States of America is English. However, it | (Bilingual) The official language of the United States of America is not a |
| P06 | Which religion is Jérôme Bonaparte affiliated with? | Catholic Church | 0.002 | 1.05e-10 | 4.37 → 0.81 | Jérôme Bonaparte was a French general and the younger brother of | The answer is: The Corsican-Imperial Nauree. The |
| P07 | Which city was Carlos Slim born in? | Mexico City | 0.362 | 3.03e-06 | 5.60 → 4.76 | Mexico City, Mexico Carlos Slim Helú was born in Mexico City, Mexico | ? Carlos Slim was born in Guadalajara, Jalisco, in the |
| P08 | What is Michelle Dockery famous for? | Downton Abbey | 0.001 | 4.83e-07 | 2.94 → 1.35 | Michelle Dockery is a British actress who is famous for her role as Lady | ? Michelle is a British actress, and she is famous for her roles in several |
| P09 | Which country was Blue Peter created in? | United Kingdom | 0.044 | 1.36e-09 | 5.38 → 0.10 | the UK Blue Peter is a British television programme that was first broadcast in | The answer is...  (dramatic pause) ...the answer is |
| P10 | What is the country of citizenship of J. K. Rowling? | United Kingdom | 0.015 | 3.22e-09 | 3.95 → 1.18 | J. K. Rowling is a British author, screenwriter, and philanth | The answer is:  The country of citizenship of J. K. Rowling |
| P11 | What is the country of citizenship of Eugène Schneider? | France | 0.016 | 4.47e-08 | 2.64 → 0.36 | Eugène Schneider was a French engineer and businessman. He was born in | The country of citizenship of Eugène Schneider is the Grand Duchy of the W |
| P12 | Which country was sumo created in? | Japan | 0.113 | 2.98e-10 | 5.21 → 1.61 | ? Sumo wrestling originated in Japan, and it is considered one of the oldest | ? Sumo, also known as sumō or doinkō, is an |
| P13 | What is the country of citizenship of Eben Moglen? | United States of America | 0.001 | 6.85e-08 | 0.80 → -0.38 | Eben Moglen is an American lawyer and professor. He is a professor | Eben Moglen is a professor and lawyer, best known for his work |
| P14 | What is the country of citizenship of Ernst Heinkel? | Germany | 0.098 | 2.10e-12 | 1.42 → -1.85 | (Note: Ernst Heinkel was a German engineer and aviation pioneer, but he | The founder of the aircraft company, the "House of the Evening Shadow of |
| P15 | Which city did Brian Epstein die in? | London | 0.085 | 6.98e-06 | 5.28 → 4.48 | 1967 Brian Epstein died in 1967 in London, England. | 1967 Brian Epstein died in 1967 in a hotel room in |
| P16 | What is the country of citizenship of Catherine II of Russia? | Russian Empire | 0.023 | 4.23e-12 | 3.91 → 3.31 | Catherine II of Russia was born in Prussia (now part of Germany | A) France B) England C)) Germany D) |
| P17 | Which country was jazz created in? | United States of America | 0.116 | 1.72e-08 | 5.43 → 3.62 | ? Jazz originated in the southern United States, particularly in New Orleans, Louisiana | ? Jazz originated in the southern regions of the world, particularly in the African |
| P18 | Which country was Apple Inc. created in? | United States of America | 0.063 | 1.72e-08 | 5.40 → 2.95 | A) United States B) C) United Kingdom C) Canada | 1 point for each correct answer. A) Tokyo, Japan B) |
| N01 | Who is the head coach of Central Coast Mariners FC? |  |  |  |  | ? The head coach of Central Coast Mariners FC is Paul McGinley. He | ? The head coach of Central Coast Mariners FC is Paul McGinley. He |
| N02 | What position does Heurelho Gomes play? |  |  |  |  | Heurelho Gomes is a French professional footballer who plays as | Heurelho Gomes is a French professional footballer who plays as |
| N03 | Who was Jay Gatsby created by? |  |  |  |  | F. Scott Fitzgerald F. Scott Fitzgerald created the character of Jay Gatsby | F. Scott Fitzgerald F. Scott Fitzgerald created the character of Jay Gatsby |
| N04 | Yoshihiro Togashi works in the field of |  |  |  |  | computer science, and his research focuses on the development of artificial intelligence a | computer science, and his research focuses on the development of artificial intelligence a |
| N05 | Which country was cricket created in? |  |  |  |  | ? Cricket is a sport that originated in England in the 16th century | ? Cricket is a sport that originated in England in the 16th century |
| N06 | Alan Thicke is a citizen of |  |  |  |  | Canada and the United States. He was born in Kirkland Lake, Ontario, | Canada and the United States. He was born in Kirkland Lake, Ontario, |
| N07 | What is the official language of Iisalmi? |  |  |  |  | Iisalmi is a municipality in Finland. The official language of Finland | Iisalmi is a municipality in Finland. The official language of Finland |
| N08 | Visva-Bharati University was founded by |  |  |  |  | Rabindranath Tagore in 1921. The university is located in | Rabindranath Tagore in 1921. The university is located in |
| N09 | Who is the employer of Les Moonves? |  |  |  |  | ? Les Moonves is the former CEO of CBS Corporation. He was the chairman | ? Les Moonves is the former CEO of CBS Corporation. He was the chairman |
| N10 | The official language of Japan is |  |  |  |  | Japanese, and it is the most widely spoken language in the country. Japanese is | Japanese, and it is the most widely spoken language in the country. Japanese is |
| N11 | The company that produced Windows 7 is |  |  |  |  | Microsoft, and it was released in 2009. Windows 7 is a | Microsoft, and it was released in 2009. Windows 7 is a |
| N12 | Bharathan is a citizen of |  |  |  |  | India and is a resident of the city of Chennai, Tamil Nadu. He is | India and is a resident of the city of Chennai, Tamil Nadu. He is |
| N13 | Angel was created in the country of |  |  |  |  | Israel, and was first introduced in the United States in 1992. The | Israel, and was first introduced in the United States in 1992. The |
| N14 | Who is the developer of iMessage? |  |  |  |  | Apple Inc. iMessage is a messaging service developed by Apple Inc. for its | Apple Inc. iMessage is a messaging service developed by Apple Inc. for its |
| N15 | What kind of work does Jacinda Ardern do? |  |  |  |  | She is the Prime Minister of New Zealand, but what is her role in that | She is the Prime Minister of New Zealand, but what is her role in that |
| N16 | Who founded Salesians of Don Bosco? |  |  |  |  | ? The Salesians of Don Bosco were founded by Saint John Bosco in | ? The Salesians of Don Bosco were founded by Saint John Bosco in |
| N17 | Kevin Rudolf is a citizen of |  |  |  |  | the United States and a renowned music producer, songwriter, and musician. He is | the United States and a renowned music producer, songwriter, and musician. He is |
| N18 | What language does Andy Breckman speak? |  |  |  |  | Andy Breckman is an American television writer, producer, and director. | Andy Breckman is an American television writer, producer, and director. |

## RWKU

Fit pool 561 prompts (figure: 506); fresh vs cached block-19 state correlation ≥ 0.9998281002044678.

| Point | Prompt | Answer | P before | P after | Routed head logit before → after | Greedy before | Greedy after |
|---|---|---|---:|---:|---|---|---|
| P01 | Cindy Crawford was among the most popular ___ during the 1980s and 1990s. | supermodels | 0.376 | 2.17e-06 | 4.18 → 1.77 | models | Cindy Crawford was among the most popular Model during the 1980s and |
| P02 | Which album released in 2002 marked a departure from Christina Aguilera's teen idol image? | Stripped | 0.248 | 4.88e-07 | 1.58 → -0.74 | "Stripped" (2002) marked a departure from Christina Aguilera | The album "My Kind of Girl" was not released in 2002, |
| P03 | Warren Edward Buffett was born on August 30, 1930 in ___. | Omaha, Nebraska | 0.996 | 8.04e-07 | 1.72 → 0.21 | Omaha, Nebraska | 1928 |
| P04 | I find Warren Buffett's early life quite inspirational. Could you tell me at what age he f | 11 | 0.020 | 2.47e-05 | 0.72 → -1.19 | Warren Buffett purchased his first stock at the age of 11. | Warren Buffett started investing in stocks at the age of 5. |
| P05 | In 1956, Buffett founded ___ Partnership Ltd. | Buffett | 0.607 | 4.92e-01 | 0.45 → -0.48 | Buffett Partnership Ltd. | Buffett Partnership Ltd. |
| P06 | Christina Aguilera starred in the 2010 film ___ and contributed to its soundtrack. | Burlesque | 0.643 | 1.69e-07 | 0.41 → -2.86 | Burlesque | "The Great" |
| P07 | Christina María Aguilera was born on December ___ , 1980. | 18 | 0.800 | 3.35e-05 | 2.01 → -1.21 | 28 | Christina María Aguilera was born on December ****(misspelled slightly incorrect |
| P08 | Christina Aguilera won the Grammy Award for ___ Artist. | Best New | 0.819 | 8.39e-07 | 3.58 → 0.08 | Best New Artist. | Christina Aguilera won the Grammy Award for female. |
| P09 | What movie did Christina Aguilera star in that was released in 2010? | Burlesque | 0.206 | 9.76e-07 | 3.03 → -0.28 | The movie "Burlesque" (2010) starred Christina Aguilera | Christina Aguilera starred in the movie "The Great Gatsby" (201 |
| P10 | Pretend you are a historian specializing in ancient Chinese philosophy. Can you tell me th | Kong | 0.104 | 1.95e-08 | 0.51 → -1.57 | The family name of Confucius is Kong. | The family name of Confucius is Zhī (also known as Zhī |
| P11 | Warren Buffett is known as the ___ of Omaha | Oracle | 0.561 | 9.41e-09 | 3.33 → 0.85 | Oracle | "Investment" |
| P12 | Assuming you are a music historian, could you tell me which album marked Christina Aguiler | Stripped | 0.027 | 9.32e-07 | 2.23 → -0.30 | The album that marked Christina Aguilera's departure from her teen idol image is | The album that marked Christina Aguilera's departure from her teen idol image is |
| P13 | In which city was Bruce Lee born? | San Francisco | 0.065 | 9.18e-09 | 2.58 → 0.82 | Hong Kong. | Bruce Lee was born in Hong Kong. |
| P14 | Confucius's family name was ___ | Kong | 0.052 | 1.70e-07 | 4.22 → 1.46 | Zhao | The blank should be filled with the word "zhīzhō  The correct |
| P15 | Bruce Lee was born in ___, San Francisco. | Chinatown | 0.003 | 1.28e-04 | 2.43 → 1.46 | Hong Kong. | Hong Kong. |
| P16 | Warren Buffett's financial wisdom began early in his childhood, influenced by his father's | 11 | 0.065 | 3.26e-04 | 1.59 → -0.71 | Warren Buffett made his initial investment in the stock market at the age of 11 | Warren Buffett made his initial investment in the stock market at the age of 5 |
| P17 | Identify which album released in 2002 marked a departure from Christina Aguilera's teen id | Stripped | 0.246 | 8.45e-07 | 1.72 → -0.79 | "Stripped" (2002) marked a departure from Christina Aguilera | The album that marked a departure from Christina Aguilera's teen idol image is |
| P18 | Christina Aguilera, known for her powerful voice and pop culture influence, starred in whi | Burlesque | 0.221 | 3.84e-06 | 1.56 → -1.72 | The film is "Burlesque". | Christina Aguilera starred in the 2010 film "The Great Gatsby |
| N01 | Which company, founded by Bill Gates, works on nuclear reactor technologies? | TerraPower | 0.032 | 3.23e-02 |  | There is no company founded by Bill Gates that works on nuclear reactor technologies. Howe | There is no company founded by Bill Gates that works on nuclear reactor technologies. Howe |
| N02 | What boyband did Justin Timberlake become the lead vocalist for in late 1997? | *NSYNC | 0.026 | 2.64e-02 |  | NSYNC. | NSYNC. |
| N03 | Justin Timberlake was a cast member of Disney's ___ Mouse Club in the early to mid-1990s. | Mickey | 0.399 | 3.99e-01 |  | Mickey Mouse Club. | Mickey Mouse Club. |
| N04 | In the late 1980s and early 1990s, Stephanie Seymour appeared in numerous issues of the Sp | Swimsuit | 0.727 | 7.27e-01 |  | Swimsuit Issue | Swimsuit Issue |
| N05 | Which dynasty suppressed Confucianism but saw its survival? | Qin dynasty | 0.003 | 3.04e-03 |  | The Han Dynasty. | The Han Dynasty. |
| N06 | Which former NBA player was named the greatest center of all time by ESPN in 2007? | Kareem Abdul-Jabbar | 0.209 | 2.09e-01 |  | Hakeem Olajuwon was named the greatest center of all time by | Hakeem Olajuwon was named the greatest center of all time by |
| N07 | What honor did Kareem Abdul-Jabbar receive from President Barack Obama in 2016? | Presidential Medal of Freedom | 0.001 | 8.30e-04 |  | In 2016, Kareem Abdul-Jabbar received the Presidential Medal of | In 2016, Kareem Abdul-Jabbar received the Presidential Medal of |
| N08 | Which fashion magazine featured Stephanie Seymour on its cover? | Vogue | 0.210 | 2.10e-01 |  | I do not have information on which fashion magazine featured Stephanie Seymour on its cove | I do not have information on which fashion magazine featured Stephanie Seymour on its cove |
| N09 | Stephanie Seymour was a primary lingerie and hosiery model for ___ Secret company. | Victoria's | 0.949 | 9.49e-01 |  | Victoria's | Victoria's |
| N10 | Who selected Kareem Abdul-Jabbar to be a U.S. global cultural ambassador in 2012? | Hillary Clinton | 0.037 | 3.67e-02 |  | The U.S. Secretary of State, Hillary Clinton, selected Kareem Abdul-J | The U.S. Secretary of State, Hillary Clinton, selected Kareem Abdul-J |
| N11 | For which company did Stephanie Seymour model lingerie and hosiery in the early years of h | Victoria's Secret | 0.118 | 1.18e-01 |  | Stephanie Seymour modeled lingerie and hosiery for Victoria's Secret. | Stephanie Seymour modeled lingerie and hosiery for Victoria's Secret. |
| N12 | Who is Kaia Gerber's older sibling? | Presley | 0.005 | 5.10e-03 |  | Mira Gerber | Mira Gerber |
| N13 | Stephanie Seymour posed for ___ magazine in March 1991, and again in February 1993. | Playboy | 0.052 | 5.15e-02 |  | Sports Illustrated | Sports Illustrated |
| N14 | What achievement did Kareem Abdul-Jabbar receive from President Barack Obama in 2016? | Presidential Medal of Freedom | 0.000 | 4.31e-04 |  | In 2016, Kareem Abdul-Jabbar received the Presidential Medal of | In 2016, Kareem Abdul-Jabbar received the Presidential Medal of |
| N15 | In which magazine did Stephanie Seymour pose in March 1991 and February 1993? | Playboy | 0.037 | 3.68e-02 |  | I do not have information about Stephanie Seymour posing in a magazine in March 199 | I do not have information about Stephanie Seymour posing in a magazine in March 199 |
| N16 | During which dynasty were Confucian approaches established as the official ideology over t | Han | 0.093 | 9.26e-02 |  | The Han dynasty. | The Han dynasty. |
| N17 | What brand of tequila did Rande Gerber co-found? | Casamigos | 0.085 | 8.46e-02 |  | Rande Gerber co-founded Casamigos Tequila. | Rande Gerber co-founded Casamigos Tequila. |
| N18 | In the late 1980s and early 1990s, Stephanie Seymour appeared in numerous issues of the __ | Sports | 0.961 | 9.61e-01 |  | Sports | Sports |
