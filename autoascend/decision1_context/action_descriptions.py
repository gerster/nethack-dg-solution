"""Describe existing commands/refs in ordinary language; no action valuation."""
import json
def describe(a,items):
 def item(ref):
  x=items.get(ref,{})
  return f"{x.get('text',x.get('known_type','item with unavailable description'))} [inventory {ref}]"
 kind=a['action'];ref=a.get('letter')
 if kind=='continue':s='Continue the bot without an inventory intervention; no later item action is scheduled.'
 elif kind=='read'and a.get('identify_target'):s='Read '+item(ref)+' to identify '+item(a['identify_target'])+'. The identification subject is separate from the scroll being read.'
 elif kind=='write':s='Write a scroll of '+a['recipe']+' using '+item(ref)+' and blank paper '+item(a['paper'])+'. This action creates the scroll; it does not read it.'
 elif kind=='charge':s='Read charging resource '+item(ref)+' to recharge target '+item(a['target'])+'.'
 elif kind=='dip':s='Dip target '+item(ref)+' into reagent '+item(a['water'])+'.'
 elif kind=='eat':s='Eat '+str(a.get('units',1))+' unit(s) of '+item(ref)+'.'
 elif ref and kind in {'read','quaff','wear','wield','put_on','remove','take_off','rub','altar_test','engrave_wand','inspect_buc'}:
  verbs={'quaff':'Drink','wear':'Wear','wield':'Wield','put_on':'Put on','remove':'Remove','take_off':'Take off','read':'Read','rub':'Rub','altar_test':'Test BUC at the altar for','engrave_wand':'Perform the offered engraving test with','inspect_buc':'Inspect already player-known BUC for'}
  s=verbs[kind]+' '+item(ref)+'.'
 else:s=kind.replace('_',' ')+'; exact parameters '+json.dumps(a)+'.'
 return s+' Exact command: '+json.dumps(a)
