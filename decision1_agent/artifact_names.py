"""Public artifact names from pinned NetHack3.6.7 include/artilist.h.

objnam.c:227-237,747-753 prints an artifact name either alone or after named;
pickup.c:1510-1511 can blast/refuse artifact touch. Specialized pickup is
separate; this catalogue prevents fully identified proper names bypassing the
ordinary unnamed-weapon/tool guard. No hidden identity is inferred.
"""
SOURCE_SHA256 = '9f71fe677d02c670510fcdbb1edbe35050b8fcd0e40e7abaac8e26b1f4c0ab3e'
ARTIFACT_NAMES = ('Cleaver', 'Demonbane', 'Dragonbane', 'Excalibur', 'Fire Brand', 'Frost Brand', 'Giantslayer', 'Grayswandir', 'Grimtooth', 'Magicbane', 'Mjollnir', 'Ogresmasher', 'Orcrist', 'Snickersnee', 'Sting', 'Stormbringer', 'Sunsword', 'The Eye of the Aethiopica', 'The Eyes of the Overworld', 'The Heart of Ahriman', 'The Longbow of Diana', 'The Magic Mirror of Merlin', 'The Master Key of Thievery', 'The Mitre of Holiness', 'The Orb of Detection', 'The Orb of Fate', 'The Palantir of Westernesse', 'The Platinum Yendorian Express Card', 'The Sceptre of Might', 'The Staff of Aesculapius', 'The Tsurugi of Muramasa', 'Trollsbane', 'Vorpal Blade', 'Werebane')
