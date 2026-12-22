"""Add the REGAIN command dispatcher and VIO diagnostic scope to the replay-command translation unit."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = args.source.read_text()
    changes = {
        '#include "virtual_update.h"': '#include "virtual_update.h"\n#include "protocol.h"',
        "int main(int argc,char**argv){": """int main(int argc,char**argv){
 regain::Protocol direct;
 try {
   direct.configure(argc,argv);
 } catch (const std::exception& error) {
   std::cerr << error.what() << "\\n";
   return 2;
 }""",
        '  if(cmd=="E")break;': """  if(cmd=="E")break;
  try {
    if(direct.dispatch(cmd,z,s,fuse,-Ric.transpose()*pIinC))continue;
  } catch (const std::exception& error) {
    std::cerr << error.what() << "\\n";
    return 19;
  }""",
        "   double c0=now_s();": "   double c0=now_s();\n   const double regain_before_propagation_s=s->_timestamp;",
        "   geo.propagate_bias(t);": """   if(s->_timestamp>regain_before_propagation_s){
    try {
      direct.after_propagation(s);
    } catch(const std::exception& error){
      std::cerr << error.what() << "\\n";
      return 19;
    }
   }
   geo.propagate_bias(t);""",
        "msckf.update(s,ready);": 'regain::VioScope vio("msckf");msckf.update(s,ready);',
        "msckf_sp.update(s,ready);": 'regain::VioScope vio("msckf_sp");msckf_sp.update(s,ready);',
        "slam.update(s,group);": '{regain::VioScope vio("slam");slam.update(s,group);}',
    }
    for old, new in changes.items():
        if source.count(old) != 1:
            raise ValueError(f"Expected one insertion point: {old!r}")
        source = source.replace(old, new)
    args.output.write_text(source)


if __name__ == "__main__":
    main()
