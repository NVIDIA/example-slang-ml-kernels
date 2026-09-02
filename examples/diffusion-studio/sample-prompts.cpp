// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "sample-prompts.h"

// Add new prompts to this array. One will be randomly selected at startup.
const char* const kSamplePrompts[] = {
    "A 1980s retro-futuristic vision of a bustling city on Mars. Domed habitats with neon signs "
    "in pink and teal. A sleek, chrome hover-car parked in the foreground with gull-wing doors "
    "open. In the background, a massive Earth hangs in the sky. Aesthetic: grainy film stock, "
    "VHS glitch subtle textures, vibrant synthwave color palette, highly detailed.",

    "An impossible architectural marvel: a library where the shelves are made of flowing "
    "waterfalls and the books are glowing crystals. The floor is a polished dark marble "
    "reflecting the bioluminescent light of the books. In the center, a spiral staircase made "
    "of translucent emerald glass winds upward into a starry nebula sky. Ethereal, dreamlike, "
    "intricate details, wide-angle architectural photography.",

    "A hyper-realistic, close-up portrait of an elderly artisan woodworker in a sun-drenched "
    "workshop. Dust motes dance in the golden light. Every wrinkle on his face tells a story; "
    "his eyes are a piercing blue. He is holding a finely carved wooden bird. The background is "
    "softly blurred (bokeh), showing racks of antique tools. 8k resolution, cinematic lighting, "
    "shot on 35mm lens, f/1.8.",

    "Macro photography of a translucent glass butterfly perched on a flower made of liquid gold. "
    "The butterfly's wings are perfectly clear with delicate iridescent veins. Small droplets of "
    "morning dew are scattered on the petals, reflecting the entire meadow inside each drop. "
    "High contrast, sharp focus, vibrant nature photography, National Geographic style.",

    "A surreal close-up photograph of a human skull carved entirely out of translucent, melting "
    "glacier ice. Inside the ice skull, a complex ecosystem of glowing bioluminescent mushrooms "
    "and moss is growing. Water drips from the melting ice onto a surface of rusted iron gear "
    "cogs. Hyper-realistic textures, macro lens focus, cold color palette with neon green accents.",

    "A dynamic sports photograph capturing a parkour athlete mid-air, leaping across a gap "
    "between two concrete brutalist buildings. An explosion of colored chalk powder (red, deep "
    "blue, gold dust) erupts from their clothing, freezing the motion around them. Their muscles "
    "are tense, expression focused. Harsh afternoon sunlight, high shutter speed capture, shot "
    "on Canon EOS R3.",

    "A gritty, cinematic still from a 1940s noir detective film set in a futuristic cyberpunk "
    "Tokyo. A detective in a trench coat and fedora stands under a flickering neon sign that "
    "reads 'Ramen' in Japanese kanji. Rain streaks down his face, reflecting the neon. He "
    "holds a glowing data-pad instead of a notebook. The street is wet asphalt reflecting "
    "towering skyscrapers. Film grain aesthetic, high contrast black and white with selective "
    "neon coloring.",

    "A wide-angle landscape photograph of a Solarpunk city built into steep terraced cliffs. "
    "Skyscrapers are constructed from curved timber beams and glass, covered in cascading "
    "vertical vegetable gardens and solar glass panels. Airships with canvas sails dock at upper "
    "levels. Below, people walk on elevated wooden pathways. Golden hour lighting, optimistic "
    "atmosphere, incredibly detailed architecture.",

    "A candid portrait of an elderly woman with a face full of expressive wrinkles and wild, "
    "curly silver hair. She is laughing heartily, head thrown back. She is wearing a chunky, "
    "hand-knitted wool sweater full of colorful patterns. She is sitting by a window in a "
    "cluttered artist's studio during a rainstorm; soft, diffused daylight illuminates her face. "
    "Film photography style, natural skin texture.",

    "A whimsical surrealist painting shows a cozy living room where all the furniture is "
    "overgrown with coral reefs. A sofa is made of soft brain coral, a lamp is a glowing "
    "anemone, and colorful fish swim through the air as if it were water. Sunlight filters down "
    "from above like through the ocean surface. Oil painting texture, vibrant colors, dreamlike "
    "quality.",

    "Extreme macro photography of the intricate inner workings of an antique pocket watch. "
    "Gears made of brass and blued steel are interlocked, showing tiny scratches, dust "
    "particles, and trace amounts of dried oil lubricant. Ruby jewel bearings catch the light. "
    "The focus is razor-sharp on the central escapement mechanism.",

    "A chilling photograph of a solitary lighthouse keeper standing on the catwalk of a rusted "
    "lighthouse during a violent ocean storm. Massive waves crash against the base below. The "
    "light beam from the tower cuts through thick, volumetric fog and rain, illuminating "
    "something massive and indistinct tentacle-like in the churning water. Eerie atmosphere, "
    "desaturated cold tones, cinematic composition.",

    "A sumptuous, rustic food photography spread on an old wooden table. A whole roasted chicken "
    "with crispy herb skin, surrounded by bowls of steaming root vegetables, loaves of sourdough "
    "bread, and glasses of red wine. The lighting is chiaroscuro style -- a single shaft of "
    "dramatic side-light from a window, making the food glow against a dark background. Shallow "
    "depth of field.",

    "A photograph of a Time Traveler's Suitcase. It is an old, worn leather suitcase, but the "
    "front is open, revealing a swirling vortex portal showing a glimpse of Ancient Rome inside. "
    "Various anachronistic items are spilling out of the portal onto the floor: a Roman gladius "
    "sword next to a 1980s cassette player and a futuristic ray-gun. The suitcase sits on a "
    "dusty attic floor.",

    "An avant-garde fashion editorial photograph. A non-binary model strikes a dramatic pose on "
    "a black volcanic sand beach. They are wearing a sculptural, architectural outfit made "
    "entirely of dichroic glass shards and matte black feathers that refract the light into "
    "rainbows. The lighting is overcast, diffused, and moody. The texture of the glass against "
    "the soft feathers is razor-sharp. 8k resolution, shot on medium format film.",

    "A film still composed in the distinct style of Wes Anderson. A perfectly symmetrical, "
    "wide-angle shot of the concierge desk at The Grand Submarine Hotel. The color palette is "
    "strictly pastel pink, faded mustard yellow, and muted teal. An elderly concierge with a "
    "perfectly waxed mustache and a purple uniform stands exactly center-frame. Everything is "
    "meticulously organized and quirky. Flat, even lighting.",

    "Deep underwater photography of a scuba diver examining the massive, rusted propeller of a "
    "sunken WWII freighter ship. Thick light rays (caustics) shimmer down from the ocean surface "
    "far above, illuminating suspended particulate matter and schools of fish swimming through "
    "the wreckage. The diver's torch cuts through the deep blue gloom. Barnacles and marine "
    "growth cover the metal.",

    "A gritty portrait of a cyberpunk mechanic in a dimly lit, greasy workshop. They are rolling "
    "up their sleeve to reveal a complex forearm prosthesis made of brushed titanium, exposed "
    "copper wiring, and synthetic carbon-fiber musculature that seamlessly integrates into their "
    "real skin at the elbow. Grease stains and scars around the integration point. Realistic "
    "textures, shallow depth of field.",

    "A sweeping landscape photograph of a colossal brutalist science-fiction megastructure rising "
    "out of a desert canyon. The building is so vast it has its own weather system near the top. "
    "Tiny exploration rovers are visible at the very base, providing scale. The concrete is "
    "weathered and stained. Sunset lighting casts incredibly long shadows across the desert "
    "floor.",

    "A documentary-style photograph of a bustling street market in Ancient Rome, circa 100 AD. "
    "People are wearing historically accurate wool and linen tunics (not generic fantasy "
    "clothes). A vendor sells fish from a stone counter. The street is paved with large stones. "
    "In the background, the Colosseum is visible under scaffolding for repairs. The light is "
    "dusty midday sun. No modern elements.",

    "A surreal nature photograph deep inside a dark jungle at night. The scene is illuminated "
    "entirely by glowing bioluminescent flora and fauna. Ghost fungi emit a soft green light, "
    "and strange, glowing blue tree frogs sit on leaves. The ground is covered in glowing moss "
    "pathways. Long exposure photography style, magical atmosphere.",

    "A photograph of an eccentric collector's extremely cluttered study. Every surface is "
    "covered: floor-to-ceiling bookshelves overflowing with old books, antique globes hanging "
    "from the ceiling, taxidermy birds, geological specimens, Persian rugs layered on the floor, "
    "and piles of vintage maps. Warm, cozy lighting from several Tiffany lamps. The level of "
    "detail is overwhelming and dense.",

    "Macro photography abstract. Magnetic ferrofluid spiking into alien, metallic architectural "
    "shapes, submerged in a liquid vortex of swirling neon acrylic inks (magenta, cyan, lime "
    "green). The lighting highlights the metallic, oily sheen of the ferrofluid against the "
    "translucent, mixing inks.",

    "A powerful, candid photojournalism shot of a weary firefighter sitting on a curb, "
    "exhausted, after battling a major forest fire. Their face is covered in soot and sweat, "
    "their helmet is off by their feet, and their eyes are staring emptily at the ground with a "
    "thousand-yard stare. In the background, out of focus, smoke rises from blackened trees. "
    "Overcast, diffused daylight. Film grain.",

    "A gritty photojournalism photograph taken from a shattered high-rise window overlooking a "
    "burning metropolis immediately after a nuclear exchange. In the far distance, multiple "
    "glowing mushroom clouds rise into a sky choked with orange and black smoke. Below, the city "
    "skeletal structures are engulfed in fire storms. Thick ash falls like snow, coating the "
    "broken glass and office debris in the foreground. Harsh, apocalyptic lighting, grainy film "
    "texture.",
};

const int kSamplePromptCount = sizeof(kSamplePrompts) / sizeof(kSamplePrompts[0]);
